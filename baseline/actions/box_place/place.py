"""Place a freely simulated box after the existing five-second hold (v1.0)."""
from dataclasses import dataclass
from pathlib import Path
import sys

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(1, str(ROOT.parent / "box_lift" / "box_hold_5s"))
from hold import ApproachMonitor, DT, GOAL, HOLD, PREP, SIZE, HoldEnv, Policy, ramp, sample, summarize


@dataclass(frozen=True)
class PlacePolicy:
    descend_m_s: float
    open_s: float


def prepare(env, offset, show=None):
    env.reset(*offset)
    env.monitor = ApproachMonitor(env, True)
    env.pickup_xy = env.d.xpos[env.box, :2].copy()
    env.grasp_bias = .075
    def hook(phase):
        return (lambda e: show(e, phase)) if show else None

    env.approach_stationary(.27, .012, hook("Approach"))
    env.monitor.approaching = False
    env.hold_start = env.d.time + PREP
    env.pitch_map = None
    env.pitch_cmd = 0.
    env.level_gain = 1.5
    rows = []
    def record(e):
        rows.append(sample(e, round(e.d.time - env.hold_start, 6), False))

    env.physics_check = record
    def after_lift_step(e):
        if getattr(e, "lift_start_time", None) is None:
            e.closed_grip = e.d.ctrl[e.arms].copy()
        if not rows and abs(e.d.time - env.hold_start) < 1e-6:
            record(e)
        if show:
            show(e, "Hold" if e.d.time >= env.hold_start else "Grasp / lift")

    env.follow(GOAL, Policy.load(), after_lift_step, seconds=PREP + HOLD)
    result = summarize(rows)
    result.update(env.monitor.result())
    if (not result["passed"] or len(rows) != 1 + round(HOLD / env.m.opt.timestep)
            or result["max_shift_before_lift_mm"] > 5):
        raise RuntimeError(f"Lift/hold prerequisite failed: {result}")
    env.level_gain = 0.
    env.physics_check = env.monitor = None
    return result


def observe(env):
    h, both, _, up, side = env.metrics()
    floor_n = 0.
    force = np.empty(6)
    for i, c in enumerate(env.d.contact):
        a, b = c.geom
        if (a == env.floor and b == env.boxgeom) or (b == env.floor and a == env.boxgeom):
            mj.mj_contactForce(env.m, env.d, i, force)
            world_z = c.frame.reshape(3, 3)[:, 2] @ force[:3]
            floor_n += world_z if b == env.boxgeom else -world_z
    dof = env.m.jnt_dofadr[env.m.joint("floor_box_joint").id]
    return dict(bottom_m=h, floor_N=float(floor_n),
                floor_ratio=float(floor_n / (env.m.body_mass[env.box] * -env.m.opt.gravity[2])),
                left_N=float(side[0]), right_N=float(side[1]), bilateral=bool(both),
                tilt_deg=float(np.rad2deg(np.arccos(np.clip(up, -1, 1)))),
                vz_m_s=float(env.d.qvel[dof+2]),
                speed_m_s=float(np.linalg.norm(env.d.qvel[dof:dof+3])))


def rollout(env, policy, show=None, record=None):
    start_time = env.d.time
    origin = env.d.xpos[env.box, :2].copy()
    q = env.d.ctrl[env.arms].copy()
    lifted_q = q.copy()
    progress = 0.
    env.pitch_cmd = 0.
    env.level_gain = 1.5
    dt = env.m.opt.timestep
    stable = 0
    supported_steps = round(.32 / dt)
    events = {}
    peak_floor = peak_drift = peak_descent = 0.
    min_release_ratio = float("inf")
    phase = "Lower"
    reason = "Ground support timed out"
    obs = observe(env)
    retract_s = 1.20
    for _ in range(round((20 + policy.open_s + retract_s + 1.1) / DT)):
        if phase in ("Lower", "Confirm support"):
            # Reduce speed near touchdown. Stop downward motion once weight transfers.
            speed = np.clip(1.8 * max(obs["bottom_m"], 0.), .006, policy.descend_m_s)
            if obs["floor_ratio"] < .95:
                progress = min(1.45, progress + speed * DT / GOAL)
            elif obs["floor_ratio"] > 1.25:
                progress -= .006 * DT / GOAL
            q = env.level(lifted_q + progress * (env.closed_grip - lifted_q))
        elif phase == "Settle":
            q = env.open
        env.d.ctrl[env.arms] = q
        env.d.ctrl[env.wheels] = 0.
        failed = False
        for _ in range(env.substeps):
            if phase == "Open arms":
                elapsed = env.d.time + dt - opened_at
                unload = ramp(elapsed / policy.open_s)
                retract = ramp((elapsed - policy.open_s) / retract_s)
                release_bias = np.clip(release_bias + dt * .045 * (1.12 - obs["floor_ratio"]), -.03, .03)
                relaxed = rest_q + (.009 * unload + release_bias) * (env.closed_grip - lifted_q)
                q = (1.-retract) * (release_q + unload * (relaxed - release_q)) + retract * env.open
                env.d.ctrl[env.arms] = q
            mj.mj_step(env.m, env.d)
            obs = observe(env)
            t = env.d.time - start_time
            r = obs["floor_ratio"]
            drift = float(np.linalg.norm(env.d.xpos[env.box, :2] - origin))
            peak_drift = max(peak_drift, drift)
            peak_floor = max(peak_floor, r)
            peak_descent = max(peak_descent, -obs["vz_m_s"])
            if record is not None:
                record.append(dict(t_s=round(t, 6), phase=phase, **obs, drift_m=drift))
            if r > .05:
                events.setdefault("touchdown_s", round(t, 6))
            if phase in ("Lower", "Confirm support"):
                grounded = (.90 <= r <= 1.35 and abs(obs["bottom_m"]) <= .003
                            and obs["speed_m_s"] < .025 and obs["tilt_deg"] < .5)
                stable = stable + 1 if grounded else 0
                if obs["bottom_m"] > .003 and not obs["bilateral"]:
                    failed, reason = True, "Lost bilateral grip above ground"
            else:
                min_release_ratio = min(min_release_ratio, r)
                if np.linalg.norm(env.d.xpos[env.box, :2] - release_xy) > .02:
                    failed, reason = True, "Box moved over 2 cm during release"
                if r < .70:
                    failed, reason = True, "Ground unloaded during release"
                if phase == "Settle" and (max(obs["left_N"], obs["right_N"]) > .05
                        or not .95 <= r <= 1.05 or obs["speed_m_s"] > .015):
                    failed, reason = True, "Box not independently supported after opening"
            if drift > .20 or obs["tilt_deg"] > 7 or peak_descent > .15:
                failed, reason = True, "Exceeded placement motion limits"
            if failed:
                break
        if env.d.warning.number.any() or not np.isfinite(env.d.qpos).all():
            raise RuntimeError("Numerical error during placement")
        if show:
            show(env, phase, obs)
        if failed:
            break
        if phase in ("Lower", "Confirm support"):
            phase = "Confirm support" if "touchdown_s" in events else "Lower"
            if stable >= supported_steps:
                opened_at = env.d.time
                events["open_s"] = round(opened_at-start_time, 6)
                events["confirmed_duration_s"] = round(stable * dt, 6)
                release_q = q.copy()
                release_bias = 0.
                # Target the current pose with gravity compensation to remove grip preload
                # before moving the unloaded forearms outward.
                dofs = np.array([ik.dofs for ik in env.iks])
                qadr = np.array([ik.qadr for ik in env.iks])
                gravity = env.d.qfrc_bias[dofs] - env.d.qfrc_passive[dofs]
                rest_q = env.d.qpos[qadr] + gravity / env.m.actuator_gainprm[env.arms, 0]
                release_xy = env.d.xpos[env.box, :2].copy()
                phase = "Open arms"
        elif phase == "Open arms" and env.d.time - opened_at >= policy.open_s + retract_s - 1e-6:
            settle_at = env.d.time
            phase = "Settle"
        elif phase == "Settle" and env.d.time - settle_at >= 1. - 1e-6:
            reason = "Completed"
            break
    return dict(passed=reason == "Completed", reason=reason, **events, duration_s=round(t,6),
                peak_floor_weight_ratio=peak_floor, max_drift_m=peak_drift,
                max_down_speed_m_s=peak_descent, final_offset_from_pickup_m=float(np.linalg.norm(env.d.xpos[env.box,:2] - env.pickup_xy)),
                min_release_floor_ratio=None
                if min_release_ratio == float("inf") else min_release_ratio, final=obs)
