"""Local v2.2 short teacher comparison. Run from the TacDex root."""
import argparse
import gc
import json
from pathlib import Path
import time

import torch

from harbor.pointgoal import evaluation
from harbor.pointgoal.core import PARENT, HORIZON, memory, save, sha, tick, update, write_json
from .model import build


def summarize(rows):
    lifted = [r for r in rows if r["grasp_lifted"]]
    return dict(n=len(rows), hits=sum(r["success"] for r in rows),
                near=sum(r["success_5cm"] for r in rows),
                mean_best_cm=100*sum(r["min_error_m"] for r in rows)/len(rows),
                grasp=len(lifted), drop=sum(r["dropped"] for r in lifted),
                any_drop=sum(r["dropped"] for r in rows),
                clean=sum(r["clean_carry"] for r in rows),
                wrist=sum(r["wrist"] for r in rows), chassis=sum(r["chassis"] for r in rows))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--updates", type=int, default=48)
    parser.add_argument("--cases", type=int, default=48)
    parser.add_argument("--seed", type=int, default=303)
    parser.add_argument("--dev", type=int, default=221213)
    parser.add_argument("--groups", default="ABCD", choices=["ABCD", "AB", "AC", "AD", "CD"])
    args = parser.parse_args()
    if args.cases % 3 or min(args.cases, args.n, args.updates) < 1:
        parser.error("Use positive sizes with balanced evaluation cases")
    root = args.folder
    root.mkdir(exist_ok=False, parents=True)
    start = time.perf_counter()
    spec = dict(vars(args), folder=str(root), version="2.2", horizon=HORIZON,
                parent_hash=sha(PARENT), gpu=torch.cuda.get_device_name(),
                sources={p.name: sha(p) for p in Path(__file__).parent.glob("*.py")})
    write_json(root / "spec.json", spec)
    print(spec, flush=True)
    evaluation.SEEDS["dev"] = args.dev
    summaries = {}
    test, bench, _ = build(args.cases, args.dev, "A", False)

    def evaluate(name, actor):
        t = tick()
        rows = evaluation.evaluate(test, actor, "dev", root / (name + ".npz"))
        write_json(root / (name + ".json"), rows)
        result = {k: summarize([r for r in rows if k == "all" or r["task"] == k])
                  for k in ("all", "Lift", "Air", "Ground")}
        result.update(eval_s=tick()-t, elapsed_s=tick()-start, **memory())
        summaries[name] = result
        write_json(root / "summary.json", summaries)
        print(name, result, flush=True)

    evaluate("T0", bench.get_policy())
    for v in args.groups:
        env, alg, cfg = build(args.n, args.seed, v, True)
        alg.train_mode()
        print("Training", v, flush=True)
        write_json(root / (v + "_ppo.json"), cfg)
        elapsed = 0.
        with (root / (v + ".jsonl")).open("w", encoding="utf8") as stream:
            for step in range(1, args.updates+1):
                stat = update(env, alg)
                elapsed += stat["seconds"]
                stat.update(step=step, time_s=elapsed, shaping=env.support_stats.tolist())
                print(json.dumps(stat, allow_nan=False), file=stream, flush=True)
                if step % 12 == 0 or step == 1:
                    print(v, step, stat, flush=True)
        actor = alg.get_policy()
        save(root / (v + ".pt"), actor.state_dict())
        if v in "CD" and not actor.arm.weight.count_nonzero():
            raise RuntimeError("Inactive arm branch")
        if v != "A" and not actor.physical.weight.count_nonzero():
            raise RuntimeError("Inactive physical branch")
        evaluate(v, actor)
        del env, actor, alg
        gc.collect()
    print("Finished", tick()-start, flush=True)


if __name__ == "__main__":
    main()
