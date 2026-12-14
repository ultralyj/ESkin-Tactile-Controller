"""PointGoal v2.2.3 local paired training, with one immutable result per seed and condition."""
import gc
import json
from pathlib import Path
import sys

import numpy as np
import torch

from harbor.pointgoal.core import HORIZON, PARENT, load, save, sha, update, write_json
from .authority_model import BOUND
from .compare import CASES, DEV, N, SEEDS, UPDATES, changes
from .loaded_model import prepare
from .planner_update import configure, LR_RATIO


def run(root):
    src = Path(__file__).parent
    spec = dict(version="2.2.3", seeds=SEEDS, modes=["F", "G"], n=N, updates=UPDATES,
                horizon=HORIZON, cases=CASES, dev=DEV, template="C", parent=sha(PARENT),
                device=torch.cuda.get_device_name(), planner_ratio=LR_RATIO, bound=BOUND,
                sources={name: sha(src / name) for name in ("loaded_train.py", "loaded_model.py",
                         "authority_model.py", "model.py", "signals.py", "planner_update.py",
                         "compare.py", "../pointgoal/environment.py", "../pointgoal/core.py",
                         "../phase1/engine.py", "../../tacdex/cartesian.py")})
    if "4060" not in spec["device"]:
        raise RuntimeError(spec["device"])
    if root.exists():
        if json.loads((root/"spec.json").read_text()) != json.loads(json.dumps(spec)):
            raise ValueError("Configuration changed")
    else:
        root.mkdir(parents=True)
        write_json(root/"spec.json", spec)
    for seed in SEEDS:
        for mode in ("GF" if seed == SEEDS[0] else "FG"):
            tag = f"{seed}-{mode}"
            path = root/(tag+".pt")
            if path.exists():
                continue
            env, alg, cfg = prepare(N, seed, True, mode)
            actor = alg.get_policy()
            stats = configure(alg, "full")
            alg.train_mode()
            if not (root/"parent.pt").exists():
                save(root/"parent.pt", actor.state_dict())
            parent = load(root/"parent.pt")
            for k, v in actor.state_dict().items():
                torch.testing.assert_close(v.cpu(), parent[k], atol=0, rtol=0)
            initial = {k: parent["planner."+k].to(env.device) for k in actor.planner.state_dict()}
            obs = env.get_observations()
            start = torch.cat((env.p.q, env.size, env.target_world.flatten(1),
                               obs["cloud"].flatten(1), env.score_world.flatten(1)), 1)
            np.save(root/(tag+"-start.npy"), start.cpu().numpy())
            other = root/f"{seed}-{'G' if mode == 'F' else 'F'}-start.npy"
            if other.exists():
                np.testing.assert_array_equal(start.cpu().numpy(), np.load(other))
            write_json(root/(tag+"-config.json"), dict(ppo=cfg, planner=stats, authority=mode))
            print("Training", tag, flush=True)
            elapsed = 0.
            with (root/(tag+".jsonl")).open("x", encoding="utf8") as log:
                for step in range(1, UPDATES+1):
                    row = update(env, alg)
                    elapsed += row["seconds"]
                    supported, opened, leaks = env.counts.tolist()
                    if leaks or opened != (supported if mode == "G" else 0):
                        raise RuntimeError("Unexpected chassis command")
                    row.update(step=step, time_s=elapsed, planner=dict(stats),
                               supported=supported, opened=opened, leaks=leaks)
                    print(json.dumps(row, allow_nan=False), file=log, flush=True)
                    if step == 1 or step % 8 == 0:
                        print(tag, step, round(elapsed, 1), "loaded/open/leaks",
                              supported, opened, leaks, flush=True)
            for k, v in actor.reference.state_dict().items():
                torch.testing.assert_close(v, initial[k], rtol=0, atol=0)
            if stats["steps"] != UPDATES*9:
                raise RuntimeError("Optimizer count mismatch")
            write_json(root/(tag+"-changes.json"), changes(actor, initial))
            save(path, actor.state_dict())
            del alg, env, actor
            gc.collect()
    print("Training finished", flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
