"""Measure the nominal box through a fixed, five-second post-lift window."""
import argparse
import csv
import json

import mujoco as mj
import numpy as np

from controller import DT, ROOT, GoalLift, Policy, ramp

GOAL = .10
PREP = 6.
HOLD = 5.
SIZE = (.4,.5,.7)


def sample(env, t, detail):
    h, both, floor, up, normal = env.metrics()
    e = env.d
    rot = e.xmat[env.box].reshape(3,3)
    deg = np.rad2deg
    skin = [e.sensordata[idx].sum() for idx in env.touch_ids]
    row = dict(t_s=t, bottom_m=h, center_z_m=e.xpos[env.box,2],
               tilt_deg=deg(np.arccos(np.clip(up,-1,1))),
               fore_aft_deg=deg(np.arctan2(-rot[1,2],rot[2,2])),
               lateral_deg=deg(np.arctan2(rot[0,2],rot[2,2])),
               left_N=normal[0], right_N=normal[1], left_skin_N=skin[0], right_skin_N=skin[1],
               bilateral=both, floor=floor)
    if detail:
        center = e.xpos[env.box]
        points = np.zeros((2,3))
        for c in e.contact:
            if env.boxgeom not in c.geom or c.efc_address < 0:
                continue
            other = c.geom[1] if c.geom[0]==env.boxgeom else c.geom[0]
            side = env.gside[other]
            f = e.efc_force[c.efc_address]
            if side and f>1e-5:
                points[int(side<0)] += f*(rot.T@(c.pos-center))
        for i, name in enumerate(("left","right")):
            for axis, value in zip("xyz",points[i]):
                row[f"{name}_contact_{axis}_box_m"] = value/normal[i] if normal[i]>0 else None
            for j, error in enumerate(e.ctrl[env.arms[i]]-e.qpos[env.iks[i].qadr]):
                row[f"{name}_joint{j+1}_error_rad"]=float(error)
    return row


def summarize(rows):
    bottom = np.array([r["bottom_m"] for r in rows])
    tilt = np.array([r["tilt_deg"] for r in rows])
    contact = all(r["bilateral"] and not r["floor"] and
                  min(r["left_skin_N"],r["right_skin_N"])>.10 for r in rows)
    return dict(passed=bool(max(abs(bottom-GOAL))<=.01 and max(tilt)<=5 and contact),
                samples=len(rows), duration_s=rows[-1]["t_s"]-rows[0]["t_s"],
                min_bottom_m=min(bottom),max_bottom_m=max(bottom), final_bottom_m=bottom[-1],
                max_tilt_deg=max(tilt), final_tilt_deg=tilt[-1],both_loaded_all=bool(contact),
                peak_side_N=max(max(r["left_N"],r["right_N"]) for r in rows))


class HoldEnv(GoalLift):
    """Same 25 Hz control; optionally observe every 2 ms solver step during the hold."""
    def approach_stationary(self, front_distance, stop_tolerance, hook):
        # Plan to the initial box, so any motion of the object cannot extend the drive.
        target=self.d.xpos[self.box].copy()
        for i in range(round(16/DT)):
            base_rot=self.d.xmat[self.base].reshape(3,3)
            rel=base_rot.T@(target-self.d.xpos[self.base])
            box_rot=self.d.xmat[self.box].reshape(3,3)
            half_depth=abs((base_rot.T@box_rot)[1])@self.m.geom_size[self.boxgeom]
            heading=np.arctan2(rel[0],-rel[1])
            gap=-rel[1]-half_depth-front_distance
            if i*DT>4 and gap<=stop_tolerance and abs(heading)<.04:
                break
            self.step(self.open*ramp(i*DT/3), np.clip(1.65*gap,0,.25)*max(0.,np.cos(heading)),
                      np.clip(2.2*heading,-.7,.7),hook)
        else:
            raise RuntimeError("Approach could not reach the stationary pre-grasp pose")
        for _ in range(12):
            self.step(self.open,hook=hook)

    def level(self,q):
        rot=self.d.xmat[self.box].reshape(3,3)
        angle=np.arctan2(-rot[1,2],rot[2,2])
        if self.pitch_map is None:
            maps=[]
            for ik in self.iks:
                p=self.d.xpos[ik.body]+self.d.xmat[ik.body].reshape(3,3)@ik.local
                jp=np.empty((3,self.m.nv))
                jr=np.empty_like(jp)
                mj.mj_jac(self.m,self.d,jp,jr,p,ik.body)
                J=np.vstack((jp[:,ik.dofs],.14*jr[0,ik.dofs]))
                twist=np.r_[np.cross([1,0,0],p-self.d.xpos[self.box]),.14]
                maps.append(np.linalg.solve(J.T@J+.0004*np.eye(4),J.T@twist))
            self.pitch_map=np.array(maps)
        self.pitch_cmd=np.clip(self.pitch_cmd+DT*np.clip(-self.level_gain*angle,-.25,.25),-.36,.36)
        return np.array([np.clip(a,ik.limits[:,0],ik.limits[:,1])
                         for a,ik in zip(q+self.pitch_cmd*self.pitch_map,self.iks)])

    def step(self,q,speed=0.,turn=0.,hook=None):
        if getattr(self,"level_gain",0) and self.d.time>=self.hold_start-2.5:
            q=self.level(q)
        check = getattr(self,"physics_check",None)
        monitor=getattr(self,"monitor",None)
        checking=check is not None and self.d.time >= self.hold_start - 1e-6
        if not checking and monitor is None:
            return super().step(q,speed,turn,hook)
        self.d.ctrl[self.arms]=q
        self.d.ctrl[self.wheels]=[-(speed-turn*.148)/.0845,(speed+turn*.148)/.0845]
        for _ in range(self.substeps):
            mj.mj_step(self.m,self.d)
            if monitor is not None:
                monitor.observe(self)
            if checking:
                check(self)
        if self.d.warning.number.any() or not np.isfinite(self.d.qpos).all():
            raise RuntimeError("Numerical warning during hold")
        if hook:
            hook(self)


class ApproachMonitor:
    def __init__(self,env,guard):
        self.initial_xy=env.d.xpos[env.box,:2].copy()
        self.approaching=True
        self.guard=guard
        self.peak_shift=0.
        self.prelift_shift=0.
        self.contacts=set()
        self.first=None
        self.base_hit=False
        self.chassis=env.m.body("base_link").id
        self.base_geom=next(i for i in range(env.m.ngeom) if env.m.geom_bodyid[i]==self.chassis
                            and env.m.geom_type[i]==mj.mjtGeom.mjGEOM_BOX)
        self.clearance=.5

    def observe(self,env):
        if not self.approaching and getattr(env,"lift_start_time",None) is not None:
            return
        shift=float(np.linalg.norm(env.d.xpos[env.box,:2]-self.initial_xy))
        self.prelift_shift=max(self.prelift_shift,shift)
        if self.approaching:
            self.peak_shift=max(self.peak_shift,shift)
        self.clearance=min(self.clearance,mj.mj_geomDistance(env.m,env.d,self.base_geom,env.boxgeom,.5,None))
        for c in env.d.contact:
            if env.boxgeom not in c.geom or env.floor in c.geom or c.efc_address<0:
                continue
            other=c.geom[0] if c.geom[1]==env.boxgeom else c.geom[1]
            body=env.m.body(env.m.geom_bodyid[other]).name
            if self.approaching:
                self.contacts.add(body)
                if self.first is None:
                    self.first=body
            self.base_hit |= other==self.base_geom
        if self.guard and (self.base_hit or (self.approaching and (self.contacts or shift>.001))):
            raise RuntimeError("Premature contact or object motion; stopping before grasp")

    def result(self):
        return dict(max_approach_shift_mm=self.peak_shift*1000,
                    max_shift_before_lift_mm=self.prelift_shift*1000,
                    min_chassis_gap_before_lift_mm=self.clearance*1000,
                    first_approach_contact=self.first,approach_contacts=sorted(self.contacts),
                    chassis_hit_before_lift=bool(self.base_hit))


def experiment(offset, mode, *, fine=False, detail=False, display=None, initial=(0.,0.,0.),
               gain=1.,size=SIZE,stationary=False,front=.29,bias=.035,audit=False,closure=None,
               patch_z=None,stop_tolerance=.012):
    env=HoldEnv(size)
    if patch_z is not None:
        env.z_contact=patch_z
        env.open=env.pose(env.width/2+.12,-.445,patch_z,0,env.seeds)
    env.standoff += offset
    env.reset(*initial)
    if display:
        display.attach(env)
    monitor=ApproachMonitor(env,stationary)
    if stationary or audit:
        env.monitor=monitor
    if stationary:
        env.grasp_bias=bias
        env.approach_stationary(front,stop_tolerance,display)
    else:
        env.approach_goal(display)
    monitor.approaching=False
    env.hold_start=env.d.time+PREP
    env.pitch_map=None
    env.pitch_cmd=0.
    env.level_gain=gain if mode=="level" else 0.
    rows=[]
    fine_rows=[]
    def after_step(e):
        t=round(e.d.time-env.hold_start,6)
        if 0<=t<=HOLD:
            rows.append(sample(e,t,detail))
        if display:
            display(e)
    if fine:
        env.physics_check=lambda e: fine_rows.append(sample(e,round(e.d.time-env.hold_start,6),False))
    policy=Policy.load()
    if closure is not None:
        from dataclasses import replace
        policy=replace(policy,closure_m=closure)
    if mode in ("closed","level"):
        env.follow(GOAL,policy,after_step,seconds=PREP+HOLD,
                   keep_going=display.is_running if display else None)
    elif mode=="fixed":
        env.follow(GOAL,Policy.load(),after_step)
        q=env.d.ctrl[env.arms].copy()
        for _ in range(round(HOLD/DT)):
            env.step(q,hook=after_step)
    else:
        raise ValueError(mode)
    assert len(rows)==126 and rows[0]["t_s"]==0 and rows[-1]["t_s"]==5
    checks=[rows[0],*fine_rows] if fine else rows
    if fine:
        assert len(checks)==2501
    result=summarize(checks)
    if stationary or audit:
        result.update(monitor.result())
    return result,rows,checks


def write_csv(path,rows):
    with path.open("w",encoding="utf-8",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def probe(args):
    offset,mode,gain=args
    result,_,_=experiment(offset,mode,gain=gain)
    print(offset,mode,gain,json.dumps(result),flush=True)
    return result


if __name__=="__main__":
    from concurrent.futures import ProcessPoolExecutor
    cli=argparse.ArgumentParser()
    cli.add_argument("offsets",type=float,nargs="+")
    cli.add_argument("--gain",type=float,nargs="+")
    args=cli.parse_args()
    with ProcessPoolExecutor(max_workers=4) as workers:
        list(workers.map(probe,[(x,"level" if args.gain else "closed",g)
                                for x in args.offsets for g in args.gain or [0]]))
