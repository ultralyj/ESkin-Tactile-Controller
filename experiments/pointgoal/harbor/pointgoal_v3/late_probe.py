"""P1b v3.0.1. Additional training-only control check 1 s before sustained loss.

The time is chosen from a historical F rollout; no future event enters an
observation. This is not a deployable policy. Keep this separate from P1.
"""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

from harbor.pointgoal.core import read, write_json
from harbor.teacher22.edge_control import teacher, freeze
from . import probe


def windows(data):
    dual, _ = probe.paired_events(data)
    prior = data["prior_load"]
    drops = data["dropped"]
    result = []
    for i, n in enumerate(data["steps"]):
        if not prior[:n, i].any() or not drops[:n, i].any():
            continue
        t = int(prior[:n, i].argmax())
        loss = np.flatnonzero(np.convolve(~dual[t:n, i], np.ones(5), "valid") == 5)
        if loss.size and loss[0] >= 50:
            start = int(t + loss[0] - 50)
            if prior[start, i] and start <= 900:
                result.append((i, start))
    return result[:32]


def run(root):
    budget = probe.Budget(1200)
    p1 = root/"p1"
    dest = root/"late"
    dest.mkdir(exist_ok=True)
    if any(dest.iterdir()):
        raise FileExistsError(dest)
    seed = read(p1/"spec.json")["seed"]
    env, actor = teacher(32*probe.M, seed, False)
    freeze(actor, 303)
    with np.load(p1/"floor-0-0.npz") as original:
        picks = windows(original)
        assert len(picks) == 32
        keys = ("size", "start", "yaw", "goal", "rotation", "initial_error_m", "initial_pose",
                "initial_qpos", "scoring_points", "target_world", "scoring_goal")
        static = {k:torch.as_tensor(original[k], device=env.device) for k in keys}
        cases = tuple(static[k] for k in keys[:5])
    noise = probe.clouds(cases[0], seed+1)
    source, age = np.repeat(np.array(picks), probe.M, axis=0).T
    write_json(dest/"selection.json", dict(starts=picks, grid=probe.GRID))
    pairs = []
    for r in range(2):
        # All slots are load-gated. Run the F prefix from the ground.
        with patch.object(probe, "K", 0):
            trace, _ = probe.rollout(env, actor, noise, source, budget, cases=cases,
                                     seed=seed+2, starts=age, static=static)
        pairs.append(probe.score(dest, f"search-{r}", trace, static, source, age))
        del trace
    wins = []
    for i in range(32):
        s = i*probe.M
        won = [j for j in range(1, probe.M) if all(
            probe.improves("loaded", local[s], local[s+j], full[s], full[s+j])
            for local, full in pairs)]
        clean = [j for j in won if all(full[s+j]["clean_carry"] for _, full in pairs)]
        wins.append(dict(source=picks[i][0], repeated=won, clean=clean))
    n = sum(bool(w["repeated"]) for w in wins)
    result = dict(wins=wins, improved=n, passed=n >= 4, elapsed=budget.elapsed(),
                  steps=budget.steps, clean=sum(bool(w["clean"]) for w in wins))
    write_json(dest/"finished.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
