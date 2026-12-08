"""Tune one shared controller on development boxes or evaluate its frozen parameters."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict

import numpy as np

from controller import DT, ROOT, GoalLift, Policy, Score


DEV = ((.36, .46, .66), (.40, .50, .70), (.44, .54, .74))
TEST = ((.37, .52, .68), (.42, .47, .72))
DEV_GOALS = (.05, .10, .15)
NEW_GOALS = (.075, .125)
# Sample shared closure, fore/aft and additional closure per metre of lift.
CANDIDATES = [Policy(.020, -.90, .045, 2.5), Policy(.019, -1.05, .055, 3.5),
              Policy(.021, -1.15, .05, 3.5), Policy(.023, -1.05, .060, 3.5)]


def trials(job):
    size, goals, policy, baseline = job
    env = GoalLift(size, baseline=baseline)
    env.reset()
    if baseline:
        env.approach()
        values = json.loads((ROOT / "baseline_teacher.json").read_text())["parameters"]
        params = [values[k] for k in ("closure_overtravel_m", "lift_forward_offset_m", "lift_extra_closure_m")]
        scores = [Score(g) for g in goals]
        def observe(e):
            for score in scores:
                score.observe(e)
        env.grasp(params, hook=observe)
        # Match the goal controller's 6 s grasp/hold window under the last command.
        for _ in range(round((6 - 4.4) / DT)):
            env.step(env.d.ctrl[env.arms].copy(), hook=observe)
        results = [score.result() for score in scores]
    else:
        env.approach_goal()
        state = env.snapshot()
        results = []
        for goal in goals:
            env.restore(state)
            results.append(env.follow(goal, policy))
    return [dict(size_m=size, controller="fixed" if baseline else "goal", **r) for r in results]


def write(name, data):
    out = ROOT / name
    out.parent.mkdir(exist_ok=True)
    temp = out.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(out)


def run(mode, workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        if mode == "train":
            history = []
            for p in CANDIDATES:
                jobs = [(s, DEV_GOALS, p, False) for s in DEV]
                rows = [r for batch in pool.map(trials, jobs) for r in batch]
                fitness = (sum(r["success"] for r in rows),
                           -float(np.mean([r["last_second_max_error_m"] for r in rows])),
                           -max(r["peak_side_force_N"] for r in rows))
                history.append(dict(parameters=asdict(p), fitness=fitness, rows=rows))
                print("development", asdict(p), fitness, flush=True)
                write("results/training.json", history)
            best = max(history, key=lambda entry: entry["fitness"])
            write("policy.json", dict(parameters=best["parameters"], method="development_grid_search",
                                      development_cases=len(best["rows"])))
        else:
            p = Policy.load()
            jobs = [(s, DEV_GOALS + NEW_GOALS, p, baseline)
                    for s in DEV + TEST for baseline in (False, True)]
            rows = [r for batch in pool.map(trials, jobs) for r in batch]
            write("results/evaluation.json", dict(policy=asdict(p), held_out_sizes=TEST,
                  held_out_goals=NEW_GOALS, tolerance_m=.01, hold_s=1, rows=rows))
            for row in rows:
                print(row["size_m"],row["controller"],row["goal_m"],round(row["final_height_m"],4),
                      row["success"],flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=["train", "evaluate"])
    cli.add_argument("--workers", type=int, default=3)
    args = cli.parse_args()
    run(args.mode, args.workers)
