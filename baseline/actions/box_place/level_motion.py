"""Level lift and ground placement, MuJoCo teacher v1.1."""
from dataclasses import dataclass
import numpy as np
import mujoco as mj

from place import ApproachMonitor, DT, HoldEnv, SIZE, observe, ramp
from clearance import MotionAudit
from kinematics import ForearmIK


LIFT_SAMPLES = 138
HOLD_SAMPLES = 126
DESCENT_SAMPLES = 120
STEPS_PER_SAMPLE = 16


@dataclass(frozen=True)
class Settings:
    front: float = .34
    bias: float = .03
    patch_height: float = .715


class Rejected(RuntimeError):
    pass


class Monitor:
    def __init__(self, env, trace):
        self.audit = MotionAudit(env)
        self.approach = ApproachMonitor(env, True)
        self.phase = "Approach"
        self.trace = trace
        self.support_steps = 0
        self.hold_steps = 0
        self.settle_steps = 0
        self.last = None

    def observe(self, env):
        phase = self.phase
        gap, hit = self.audit.measure(env, phase)
        row = observe(env)
        skin = [float(env.d.sensordata[idx].sum()) for idx in env.touch_ids]
        row.update(t_s=round(env.d.time, 6), phase=phase, chassis_gap_m=gap, chassis_contact=hit,
                   left_skin_N=skin[0], right_skin_N=skin[1], yaw_change_deg=self.audit.yaw_deg)
        self.last = row
        if self.trace is not None:
            self.trace.append(row)
        if hit or gap < .010:
            raise Rejected(f"{phase}: chassis contact or clearance below 10 mm")
        if phase in ("Approach", "Grasp"):
            self.approach.observe(env)
            if self.approach.prelift_shift > .005:
                raise Rejected("Box moved more than 5 mm before lift")
        if row["tilt_deg"] > (2. if phase in ("Grasp", "Lift", "Hold") else 7.):
            raise Rejected(f"{phase}: tilt {row['tilt_deg']:.2f} deg")
        if phase in ("Lift", "Hold") and abs(row["yaw_change_deg"]) > 3.:
            raise Rejected(f"{phase}: yaw changed more than 3 deg")
        if phase == "Hold":
            if not (.09 <= row["bottom_m"] <= .11 and row["floor_N"] < 1e-5
                    and row["bilateral"] and min(skin) > .10):
                raise Rejected("Five-second height / bilateral contact prerequisite failed")
            self.hold_steps += 1
        if phase in ("Lower","Confirm support","Open arms","Settle") and row["vz_m_s"] < -.15:
            raise Rejected("Excessive vertical descent speed")
        if phase in ("Lower","Confirm support"):
            if row["bottom_m"] > .003 and not row["bilateral"]:
                raise Rejected("Lost bilateral grip above ground")
            good = (.90 <= row["floor_ratio"] <= 1.35 and abs(row["bottom_m"]) <= .003
                    and row["tilt_deg"] < .5 and row["speed_m_s"] < .025)
            self.support_steps = self.support_steps + 1 if good else 0
        if phase in ("Open arms","Settle"):
            if row["floor_ratio"] < .70 or np.linalg.norm(env.d.xpos[env.box,:2]-self.release_xy) > .02:
                raise Rejected("Support or position lost during opening")
        if phase == "Settle":
            if not (.95 <= row["floor_ratio"] <= 1.05 and max(row["left_N"],row["right_N"]) <= .05
                    and row["speed_m_s"] <= .015):
                raise Rejected("Box not independently supported")
            self.settle_steps += 1


def grip(env, settings, monitor, show):
    env.z_contact = settings.patch_height
    env.iks = [ForearmIK(env.m,s,"lower_outside_1_s2") for s in ("left","right")]
    env.open = env.pose(.32,-.445,env.z_contact,0.,env.seeds)
    env.approach_stationary(settings.front, .012, show)
    monitor.phase = "Grasp"
    monitor.approach.approaching = False
    x,y,_ = env.relative_box()
    y += settings.bias
    path = [env.pose(.179,y,env.z_contact,x,env.open)]
    for width in np.linspace(.179,.29,20)[1:]:
        path.append(env.pose(width,y,env.z_contact,x,path[-1]))
    path.reverse()
    for i in range(30):
        env.step(env.open + ramp((i+1)/30)*(path[0]-env.open), hook=show)
    near = touch = 0
    confirmed = False
    closing = []
    for tick in range(125):
        index = min((tick+1)/65,1.)*(len(path)-1)
        i = min(int(index),len(path)-2)
        q = path[i]+(index-i)*(path[i+1]-path[i])
        closing.append(q)
        env.step(q,hook=show)
        near = near+1 if all(np.any((env.d.sensordata[v]>=0)&(env.d.sensordata[v]<=.08))
                             for v in env.near_ids) else 0
        confirmed |= near>=2
        obs = monitor.last
        touch = touch+1 if confirmed and obs["bilateral"] and min(obs["left_skin_N"],obs["right_skin_N"])>.1 else 0
        if touch>=3 and .5*(obs["left_N"]+obs["right_N"])>=35.:
            return np.array(closing)
    raise Rejected("Bilateral grasp not confirmed")


def episode(commands, offset=(0.,0.,0.), *, trace=None, display=None,
            size=SIZE, settings=Settings(), env_factory=HoldEnv):
    """Run a frozen set of joint targets through the live contact and load gates."""
    commands = np.asarray(commands)
    total = LIFT_SAMPLES + HOLD_SAMPLES + DESCENT_SAMPLES
    if commands.shape != (total, 2, 4) or not np.isfinite(commands).all():
        raise ValueError(f"Expected {total} finite pairs of four-joint offsets")
    env = env_factory(size, chassis_contact=True)
    env.reset(*offset)
    monitor = Monitor(env,trace)
    env.monitor = monitor
    if display:
        display.attach(env)
    def show(e):
        if display:
            display(e, monitor.phase, monitor.last)

    def advance(q, steps):
        env.d.ctrl[env.arms] = q
        env.d.ctrl[env.wheels] = 0.
        for _ in range(steps):
            mj.mj_step(env.m, env.d)
            monitor.observe(env)
        if env.d.warning.number.any() or not np.isfinite(env.d.qpos).all():
            raise Rejected("MuJoCo numerical warning")
        show(env)

    try:
        closing = grip(env,settings,monitor,show)
        base_q = closing[-1]
        for i, delta in enumerate(commands):
            if i < LIFT_SAMPLES:
                monitor.phase = "Lift"
            elif i < LIFT_SAMPLES + HOLD_SAMPLES:
                monitor.phase = "Hold"
            else:
                monitor.phase = "Lower"
            q = base_q + delta
            advance(q, STEPS_PER_SAMPLE)
            if i + 1 == LIFT_SAMPLES + HOLD_SAMPLES:
                # Complete exactly five seconds at the lifted target before descent.
                remaining = round(5./env.m.opt.timestep) - monitor.hold_steps
                while remaining>0:
                    n=min(env.substeps,remaining)
                    advance(q,n)
                    remaining-=n
            if monitor.phase=="Lower" and monitor.last["floor_ratio"]>.8 and monitor.last["tilt_deg"]<.45:
                break
        monitor.phase="Confirm support"
        landed=q.copy()
        tangent = -commands[LIFT_SAMPLES - 1]
        bias=0.
        for _ in range(round(6./DT)):
            bias=np.clip(bias+DT*.08*np.clip(1.10-monitor.last["floor_ratio"],-1.,1.),-.18,.22)
            q=landed+bias*tangent
            advance(q,env.substeps)
            if monitor.support_steps>=round(.32/env.m.opt.timestep):
                break
        else:
            raise Rejected("Ground support not confirmed")
        monitor.phase="Open arms"
        monitor.release_xy=env.d.xpos[env.box,:2].copy()
        release_q=q.copy()
        dofs=np.array([ik.dofs for ik in env.iks])
        qadr=np.array([ik.qadr for ik in env.iks])
        rest=env.d.qpos[qadr]+(env.d.qfrc_bias[dofs]-env.d.qfrc_passive[dofs])/env.m.actuator_gainprm[env.arms,0]
        correction=0.
        for i in range(80):
            unload=ramp((i+1)/45)
            retract=ramp((i+1-45)/35)
            correction=np.clip(correction+DT*.05*(1.15-monitor.last["floor_ratio"]),-.04,.04)
            q=(1-retract)*(release_q+unload*(rest+(.01+correction)*tangent-release_q))+retract*closing[0]
            advance(q,env.substeps)
        monitor.phase="Settle"
        for _ in range(round(1./DT)):
            advance(q,env.substeps)
        reason="Completed"
    except RuntimeError as exc:
        reason=str(exc)
    stages=monitor.audit.stages
    n=sum(s["steps"] for s in stages.values())
    cost=sum(s["tilt_sq_sum"]+s["gap_cost_sum"]+1000*s["contact_steps"] for s in stages.values())/max(n,1)
    if display and monitor.last:
        display(env,reason,monitor.last)
    return dict(passed=reason=="Completed",reason=reason,cost=cost,stages=stages,
                max_prelift_shift_m=monitor.approach.prelift_shift,hold_steps=monitor.hold_steps,
                settle_steps=monitor.settle_steps,final=monitor.last)


