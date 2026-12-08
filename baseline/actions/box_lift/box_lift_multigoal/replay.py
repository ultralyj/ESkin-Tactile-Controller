"""Replay one size and goal with the shared teacher and optionally export observations."""
import argparse
import json
import time
from contextlib import ExitStack
from pathlib import Path

import mujoco as mj
import mujoco.viewer
import numpy as np

from controller import DT, GoalLift, Policy


class Recorder:
    def __init__(self, env, renderer, goal):
        m = env.m
        self.goal = goal
        self.renderer = renderer
        self.picture = mj.MjData(m)
        self.options = mj.MjvOption()
        self.options.flags[mj.mjtVisFlag.mjVIS_RANGEFINDER] = False
        joints = [m.joint(f"{side}_joint{k}") for side in "lr" for k in range(1, 7)]
        self.pos = [int(j.qposadr[0]) for j in joints]
        self.vel = [int(j.dofadr[0]) for j in joints]
        self.targets = [m.actuator(j.name).id for j in joints]
        sensors = np.flatnonzero(m.sensor_type == mj.mjtSensor.mjSENS_TOUCH)
        self.touch = m.sensor_adr[sensors]
        self.names = [m.sensor(i).name for i in sensors]
        self.near_names = [m.sensor(i).name for i in range(m.nsensor) if m.sensor(i).name.startswith("prox_")]
        self.frames = []

    def observe(self, env, speed, turn):
        if round(env.d.time / DT) % 2:
            return
        self.picture.qpos[:] = env.d.qpos
        mj.mj_kinematics(env.m, self.picture)
        mj.mj_comPos(env.m, self.picture)
        mj.mj_camlight(env.m, self.picture)
        self.renderer.update_scene(self.picture, camera="head_rgbd", scene_option=self.options)
        rgb = self.renderer.render().copy()
        self.renderer.enable_depth_rendering()
        depth = self.renderer.render().copy()
        self.renderer.disable_depth_rendering()
        ranges = env.d.sensordata[env.prox_ids].copy()
        valid = (ranges >= 0) & (ranges <= .08)
        self.frames.append(dict(time_s=env.d.time, goal_clearance_m=self.goal,
             head_rgb=rgb, head_depth_m=depth, q_rad=env.d.qpos[self.pos].copy(),
             qd_rad_s=env.d.qvel[self.vel].copy(), touch_normal_N=env.d.sensordata[self.touch].copy(),
             prox_m=np.where(valid, ranges, .08), prox_valid=valid,
             teacher_action_v_w_q=np.r_[speed, turn, env.d.ctrl[self.targets]]))

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {k: np.stack([f[k] for f in self.frames]) for k in self.frames[0]}
        np.savez_compressed(path, **data, touch_names=self.names, prox_names=self.near_names)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--size", nargs=3, type=float, metavar=("W", "D", "H"), default=(.40, .50, .70))
    cli.add_argument("--goal", type=float, default=.10, help="desired clearance of the lowest box corner (m)")
    cli.add_argument("--headless", action="store_true")
    cli.add_argument("--record", type=Path)
    args = cli.parse_args()
    if not .025 <= args.goal <= .18:
        cli.error("goal must be within 0.025 to 0.18 m")
    env = GoalLift(args.size)
    env.reset()
    policy = Policy.load()
    with ExitStack() as stack:
        window = None
        if not args.headless:
            window = stack.enter_context(mujoco.viewer.launch_passive(env.m, env.d))
            window.cam.lookat[:] = (0, -1.1, .75)
            window.cam.azimuth, window.cam.elevation, window.cam.distance = 30, -13, 3.6
            window.opt.flags[mj.mjtVisFlag.mjVIS_RANGEFINDER] = False
        if args.record:
            camera = stack.enter_context(mj.Renderer(env.m, height=120, width=160))
            recorder = Recorder(env, camera, args.goal)
            env.before_step = recorder.observe
        start = time.monotonic()
        def display(e):
            if window:
                if not window.is_running():
                    raise KeyboardInterrupt
                if hasattr(window, "set_texts"):
                    window.set_texts((None, None, "Goal / box clearance",
                                      f"{100*args.goal:.1f} / {100*e.metrics()[0]:.1f} cm"))
                window.sync()
                time.sleep(max(0., start + e.d.time - time.monotonic()))
        try:
            env.approach_goal(display)
            report = env.follow(args.goal, policy, display)
            print(json.dumps(report, indent=2), flush=True)
            if args.record:
                recorder.save(args.record)
            while window and window.is_running():
                mj.mj_step(env.m, env.d, nstep=env.substeps)
                display(env)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
