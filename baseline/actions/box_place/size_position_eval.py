"""Paired v1.1/v1.2 evaluation on expanded floor-box cases."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from level_motion import episode
from place import ROOT
from size_position_cases import DEVELOPMENT, HELD_OUT
from train_v1 import save

OUTPUT = ROOT / "results" / "v1.2"


def simulate(job, policy):
    split, case = job
    dx, dy, height = case
    if policy == "v1.1":
        with np.load(ROOT / "results/v1.1/policy.npz") as data:
            result = episode(data["commands"], (dx, dy, 0.), size=(.4, .5, height))
    else:
        from size_position_policy import replay
        trace = []
        result = replay(dx, dy, height, trace=trace)
        hold = [r["bottom_m"] for r in trace if r["phase"] == "Hold"]
        if hold:
            result["hold_bottom_range_m"] = [min(hold), max(hold)]
        result["peak_arm_normal_N"] = max(max(r["left_N"], r["right_N"]) for r in trace)
    return dict(split=split, dx_m=dx, dy_m=dy, height_m=height, **result)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--case-index", type=int)
    cli.add_argument("--policy", choices=("v1.1", "v1.2"), default="v1.1")
    args = cli.parse_args()
    cases = [("development", c) for c in DEVELOPMENT] + [("held_out", c) for c in HELD_OUT]
    if args.case_index is not None:
        print(json.dumps(simulate(cases[args.case_index], args.policy), allow_nan=False))
        return
    def subprocess_case(index):
        raw = subprocess.check_output([sys.executable, "-B", str(Path(__file__).resolve()),
                                       "--case-index", str(index), "--policy", args.policy])
        result = json.loads(raw)
        print(cases[index], result["reason"], flush=True)
        return result
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(subprocess_case, range(len(cases))))
    filename = "reference.json" if args.policy == "v1.1" else "evaluation.json"
    save(OUTPUT / filename, dict(policy=args.policy, cases=results))


if __name__ == "__main__":
    main()
