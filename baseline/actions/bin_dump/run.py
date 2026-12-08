"""Replay the bimanual bin-emptying baseline, using the same physics headless or live."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import time

import mujoco as mj
import numpy as np

from motion import blend, trajectory
from scene import make_model
from cases import BY_ID


def rollout(model, data, observer, viewer=None):
    control_dt, stages = trajectory()
    substeps = round(control_dt / model.opt.timestep)
    if not np.isclose(substeps * model.opt.timestep, control_dt):
        raise ValueError("Control period must be a multiple of the physics step")
    arms = np.array([[model.actuator(f"{s}_joint{i}").id for i in range(1, 5)] for s in "lr"])
    joints = model.actuator_trnid[arms, 0]
    dofs = model.jnt_dofadr[joints]
    gains = model.actuator_gainprm[arms, 0]
    touch = [np.array([model.sensor_adr[i] for i in range(model.nsensor)
                       if model.sensor(i).name.startswith(side + "_lower_")])
             for side in ("left", "right")]
    start = time.monotonic()
    grip_time = lost_time = 0.
    for phase, duration, targets in stages:
        if phase == "settle":
            data.qpos[model.jnt_qposadr[joints]] = targets[0]
            data.ctrl[arms] = targets[0]
            mj.mj_forward(model, data)
        ticks = round(duration / control_dt)
        for tick in range(ticks):
            q = blend(targets, (tick + 1) / ticks)
            data.ctrl[arms] = q + data.qfrc_bias[dofs] / gains
            for _ in range(substeps):
                mj.mj_step(model, data)
                if data.warning.number.any() or not np.isfinite(data.qpos).all():
                    raise RuntimeError(f"MuJoCo numerical warning during {phase}")
                observer.sample(phase)
                bilateral = all(data.sensordata[ids].sum() > .10 for ids in touch)
                grip_time = grip_time + model.opt.timestep if bilateral else 0.
                lost_time = 0. if bilateral else lost_time + model.opt.timestep
                if phase not in ("settle", "grasp") and lost_time > .10:
                    return "forearm_contact_lost"
            if viewer:
                if not viewer.is_running():
                    return "viewer_closed"
                viewer.sync()
                time.sleep(max(0., start + data.time - time.monotonic()))
        if phase == "grasp" and grip_time < .05:
            return "bilateral_forearm_grasp_missing"
    return "finished"


def main():
    from validation import RolloutCheck
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--case", choices=BY_ID, default="nominal")
    parser.add_argument("--output", type=Path, help="Write evaluation JSON to this path")
    args = parser.parse_args()
    model = make_model(BY_ID[args.case])
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    observer = RolloutCheck(model, data)
    if args.headless:
        context = nullcontext()
    else:
        import mujoco.viewer as viewer
        context = viewer.launch_passive(model, data)
    with context as window:
        if window:
            window.cam.lookat[:] = [0, -.41, .90]
            window.cam.distance = 2.9
            window.cam.azimuth = 27
            window.cam.elevation = -17
            window.opt.geomgroup[3] = 0
        status = rollout(model, data, observer, window)
    result = observer.result()
    result.update(version="2.2", case=args.case, status=status, mujoco=mj.__version__)
    result["success"] = bool(result["success"] and status == "finished")
    report = json.dumps(result, indent=2, allow_nan=False)
    print(report)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report + "\n", encoding="utf-8")
    return 0 if result["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
