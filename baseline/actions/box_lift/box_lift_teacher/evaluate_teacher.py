"""Evaluate the frozen checkpoint on fresh complete 2 m approach/lift episodes."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from train_teacher import NAMES,save
from task import ROOT,LiftTask


def trial(job):
    case,params=job
    env=LiftTask()
    env.reset(*case)
    env.approach()
    return dict(initial_offset_x_y_yaw=list(case),**env.grasp(params))


def parameters():
    data=json.loads((ROOT/"results/teacher.json").read_text())
    return [data["parameters"][n] for n in NAMES]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes",type=int,default=6)
    parser.add_argument("--seed",type=int,default=39127)
    parser.add_argument("--workers",type=int,default=3)
    args=parser.parse_args()
    params=parameters()
    rng=np.random.default_rng(args.seed)
    cases=rng.uniform([-.06,-.05,-.04],[.06,.05,.04],size=(args.episodes,3))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results=list(pool.map(trial,[(tuple(c),params) for c in cases]))
    report=dict(seed=args.seed,parameters=params,successes=sum(r["success"] for r in results),
                episodes=len(results),results=results)
    save(ROOT/"results/evaluation.json",report)
    print(f"Unseen poses: {report['successes']}/{report['episodes']}",flush=True)


if __name__=="__main__":main()
