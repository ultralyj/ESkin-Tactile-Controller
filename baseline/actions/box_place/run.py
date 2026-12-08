"""Replay a frozen lift-and-place teacher in MuJoCo."""
import argparse
import csv
import json
from pathlib import Path
from time import monotonic, sleep

import mujoco as mj
import mujoco.viewer
import numpy as np

from level_motion import episode

MODEL = Path(__file__).resolve().parent / "results" / "v1.1" / "policy.npz"


class Viewer:
    def __init__(self, speed):
        self.speed = speed
        self.window = None

    def attach(self, env):
        win = self.window = mujoco.viewer.launch_passive(env.m,env.d)
        win.cam.lookat[:] = (0.,-1.6,.57)
        win.cam.azimuth,win.cam.elevation,win.cam.distance = 35,-13,3.3
        win.opt.flags[mj.mjtVisFlag.mjVIS_RANGEFINDER] = False
        self.start = monotonic()

    def __call__(self, env, phase, row):
        if not self.window.is_running():
            raise KeyboardInterrupt
        labels = "Stage\nBox bottom\nTilt / yaw change\nChassis front gap\nGround / weight\nLeft | right contact"
        values = (f"{phase}\n{100*row['bottom_m']:.1f} cm\n"
                  f"{row['tilt_deg']:.2f} / {row['yaw_change_deg']:+.2f} deg\n"
                  f"{1000*row['chassis_gap_m']:.1f} mm\n"
                  f"{row['floor_N']:.2f} N / {row['floor_ratio']:.0%}\n"
                  f"{row['left_N']:.1f} | {row['right_N']:.1f} N")
        self.window.set_texts((None,None,labels,values))
        self.window.sync()
        sleep(max(0.,self.start+env.d.time/self.speed-monotonic()))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--speed",type=float,default=1.)
    cli.add_argument("--headless",action="store_true")
    cli.add_argument("--policy", choices=("v1.1", "v1.2"), default="v1.1")
    cli.add_argument("--height", type=float, default=.70, help="Physical box height in metres")
    cli.add_argument("--dx", type=float, default=0., help="World x offset in metres")
    cli.add_argument("--dy", type=float, default=0., help="World y offset from -2 m")
    cli.add_argument("--trace",type=Path,help="Write measurements from every 2 ms simulation step")
    args=cli.parse_args()
    if not 0<args.speed<=10:
        cli.error("--speed must be greater than zero and at most 10")
    if not np.isfinite([args.dx, args.dy, args.height]).all() or args.height <= 0:
        cli.error("Box offsets must be finite and height positive")
    rows=[] if args.trace else None
    viewer=None if args.headless else Viewer(args.speed)
    try:
        if args.policy == "v1.2":
            from size_position_policy import replay
            result = replay(args.dx, args.dy, args.height, trace=rows, display=viewer)
        else:
            with np.load(MODEL, allow_pickle=False) as saved:
                result = episode(saved["commands"], (args.dx, args.dy, 0.),
                                 size=(.4, .5, args.height), trace=rows, display=viewer)
        if rows:
            args.trace.parent.mkdir(parents=True,exist_ok=True)
            with args.trace.open("w",newline="",encoding="utf8") as stream:
                writer=csv.DictWriter(stream,rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
        print(json.dumps(result,indent=2),flush=True)
        if viewer and viewer.window:
            while viewer.window.is_running():
                viewer.window.sync()
                sleep(.05)
        return 0 if result["passed"] else 1
    finally:
        if viewer and viewer.window:
            viewer.window.close()


if __name__=="__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        pass
