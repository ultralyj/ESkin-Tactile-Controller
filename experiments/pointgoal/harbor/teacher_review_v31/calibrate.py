"""v3.1.1. Direct ground-start F repeats with the actual 512-slot layout."""
from pathlib import Path
import sys

import numpy as np
import torch

from harbor.pointgoal.core import read, write_json
from harbor.pointgoal_v3 import probe
from harbor.teacher22.edge_control import teacher, freeze


@torch.inference_mode()
def run(root):
    dest = root/"calibration"
    dest.mkdir(exist_ok=False)
    seed = read(root/"A/spec.json")["seed"]
    budget = probe.Budget(900)
    env, actor = teacher(512, seed, False)
    freeze(actor, 303)
    keys = "size start yaw goal rotation initial_error_m initial_pose initial_qpos scoring_points target_world scoring_goal".split()
    with np.load(root/"A/floor-0.npz") as d:
        static = {k:torch.as_tensor(d[k], device=env.device) for k in keys}
    cases = tuple(static[k] for k in keys[:5])
    noise = probe.clouds(static["size"], seed+1)
    src = np.tile(np.arange(128), 4)
    max_t = max(max(v["age"]) for v in read(root/"A/states.json").values())+50
    for rep in range(2):
        print("F from floor", rep, max_t, flush=True)
        tr, _ = probe.rollout(env, actor, noise, src, budget, cases=cases,
                              seed=seed+2, static=static, count=max_t)
        np.savez(dest/f"direct-{rep}.npz", **tr)
        del tr
    write_json(dest/"finished.json", dict(version="3.1.1", seconds=budget.elapsed(),
               steps=budget.steps, independent_scenes=128, repeats=8, updates=0))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
