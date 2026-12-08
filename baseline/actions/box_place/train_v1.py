"""Fit the placement teacher on three start poses and test a frozen policy."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from itertools import product
import json
import os

import mujoco as mj

from place import ROOT, SIZE, HoldEnv, PlacePolicy, prepare, rollout

TRAIN = [(0., 0., 0.), (.006, .004, .004), (-.006, -.004, -.004)]
TEST = [(.009, -.005, .006), (-.009, .005, -.006), (.003, .008, -.005), (-.003, -.008, .005)]
RESULTS = ROOT / "results"


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")
    tmp.replace(path)


def simulate(job):
    offset, policies = job
    env = HoldEnv(SIZE)
    case = dict(offset_x_y_yaw=offset, trials=[])
    try:
        case["hold"] = prepare(env, offset)
    except RuntimeError as error:
        case["prerequisite_error"] = str(error)
        return case
    snapshot = env.snapshot()
    for policy in policies:
        if len(policies) > 1:
            env.restore(snapshot)
        result = rollout(env, policy)
        case["trials"].append(dict(parameters=asdict(policy), **result))
    print(offset, sum(row["passed"] for row in case["trials"]), "/", len(policies), flush=True)
    return case


def main():
    policies = [PlacePolicy(speed, duration) for speed, duration in product((.025, .035, .04), (1.2, 2.0))]
    with ProcessPoolExecutor(max_workers=3) as pool:
        train = list(pool.map(simulate, [(p, policies) for p in TRAIN]))
        ranking = []
        for i, policy in enumerate(policies):
            trials = [c["trials"][i] for c in train if c["trials"]]
            rank = dict(parameters=asdict(policy), successes=sum(r["passed"] for r in trials),
                        worst_floor_ratio=max((r["peak_floor_weight_ratio"] for r in trials), default=None),
                        total_duration_s=sum(r["duration_s"] for r in trials))
            ranking.append(rank)
        ranking.sort(key=lambda r: (-r["successes"], r["worst_floor_ratio"] or float("inf"), r["total_duration_s"]))
        meta = dict(version="1.0", mujoco=mj.__version__, box_size_m=SIZE)
        save(RESULTS / "training.json", dict(**meta, method="grid_search", cases=train, ranking=ranking))
        if ranking[0]["successes"] != len(TRAIN):
            raise SystemExit("No candidate passed every training pose")
        selected = PlacePolicy(**ranking[0]["parameters"])
        save(ROOT / "policy.json", dict(**meta, parameters=asdict(selected)))
        test = list(pool.map(simulate, [(p, [selected]) for p in TEST]))
    passed = sum(bool(c["trials"] and c["trials"][0]["passed"]) for c in test)
    save(RESULTS / "evaluation.json", dict(**meta, parameters=asdict(selected), passed=passed,
                                          total=len(test), cases=test))
    print("Frozen policy:", selected, "held-out successes:", passed, "/", len(test))


if __name__ == "__main__":
    main()
