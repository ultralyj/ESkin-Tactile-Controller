"""Replay the frozen lift, hold and place sequence in MuJoCo."""
import argparse
import csv
import json
import time
from contextlib import ExitStack
from pathlib import Path

import mujoco as mj
import mujoco.viewer

from place import ROOT, SIZE, HoldEnv, PlacePolicy, observe, prepare, rollout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--speed", type=float, default=1., help="Playback speed, e.g. 0.5")
    parser.add_argument("--trace", type=Path, help="Write placement measurements at each physics step")
    args = parser.parse_args()
    if not 0 < args.speed <= 10:
        parser.error("--speed must be greater than 0 and at most 10")
    policy = PlacePolicy(**json.loads((ROOT / "policy.json").read_text())["parameters"])
    env = HoldEnv(SIZE)
    rows = [] if args.trace else None
    with ExitStack() as stack:
        show = None
        if not args.headless:
            win = stack.enter_context(mujoco.viewer.launch_passive(env.m, env.d))
            win.cam.lookat[:] = (0., -1.6, .57)
            win.cam.azimuth, win.cam.elevation, win.cam.distance = 35, -13, 3.3
            win.opt.flags[mj.mjtVisFlag.mjVIS_RANGEFINDER] = False
            started = time.monotonic()
            def show(e, phase, obs=None):
                if not win.is_running():
                    raise KeyboardInterrupt
                obs = observe(e) if obs is None else obs
                win.set_texts((None, None, "Stage\nBox bottom\nGround / weight\nLeft | right contact",
                               f"{phase}\n{100*obs['bottom_m']:.1f} cm\n"
                               f"{obs['floor_N']:.2f} N / {obs['floor_ratio']:.0%}\n"
                               f"{obs['left_N']:.1f} | {obs['right_N']:.1f} N"))
                win.sync()
                time.sleep(max(0., started + e.d.time / args.speed - time.monotonic()))

        prepare(env, (0., 0., 0.), show)
        result = rollout(env, policy, show, rows)
        print(json.dumps(result, indent=2), flush=True)
        if args.trace:
            args.trace.parent.mkdir(parents=True, exist_ok=True)
            with args.trace.open("w", newline="", encoding="utf8") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
        if show:
            show(env, result["reason"])
            while win.is_running():
                win.sync()
                time.sleep(.05)
        return 0 if result["passed"] else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        pass
