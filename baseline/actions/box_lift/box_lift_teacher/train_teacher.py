"""Episodic policy search with cross-entropy updates on physical MuJoCo returns."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
from task import LiftTask,ROOT

TRAIN_CASES=[(0.,0.,0.),(.035,.025,.025),(-.035,-.025,-.025)]
BOUNDS=np.array([[-.055,.045],[-.28,-.10],[-.028,.028]])
NAMES=["closure_overtravel_m","lift_forward_offset_m","lift_extra_closure_m"]
_task=None
_cache={}


def evaluate_case_batch(job):
    global _task
    case,candidates=job
    if _task is None:_task=LiftTask()
    env=_task
    if case not in _cache:
        env.reset(*case);env.approach()
        _cache[case]=env.snapshot()
    records=[]
    for p in candidates:
        env.restore(_cache[case])
        records.append(env.grasp(p))
    return records


def save(path,data):
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf-8")
    temp.replace(path)


def select_deployment(out,history,seed):
    """Use only training episodes: retain a clearance margin and reduce peak load."""
    eligible=[]
    for gen in history:
        for i,records in enumerate(zip(*gen["results_by_case"])):
            if all(r["success"] and r["final_bottom_m"]>=.10 for r in records):
                eligible.append((max(r["peak_side_force_N"] for r in records),
                                 -gen["fitness"][i],gen["generation"],i,records))
    if not eligible:return  # The best-return checkpoint is still available.
    peak,negative_fitness,g,i,records=min(eligible,key=lambda x:x[:4])
    gen=next(z for z in history if z["generation"]==g)
    save(out/"teacher.json",dict(method="cross_entropy_episodic_policy_search",seed=seed,
         parameters=dict(zip(NAMES,gen["actions"][i])),generation=g,train_cases=TRAIN_CASES,
         train_results=records,fitness=-negative_fitness,training_selection="lowest worst sampled single-side normal load among all successful cases with final clearance >= .10 m",training_peak_N=peak))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generations",type=int,default=3)
    parser.add_argument("--population",type=int,default=8)
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--out",type=Path,default=ROOT/"results")
    args=parser.parse_args()
    if args.population<4 or args.generations<1 or args.workers<1:parser.error("Invalid search size")
    args.out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(args.seed)
    mean=np.array([.020,-.180,.010]);sigma=np.array([.014,.028,.012])
    best=None; best_score=-np.inf; history=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for iteration in range(args.generations):
            actions=np.clip(rng.normal(mean,sigma,(args.population,3)),*BOUNDS.T)
            actions[0]=mean
            if best is not None:actions[1]=best
            cases=list(pool.map(evaluate_case_batch,[(c,actions) for c in TRAIN_CASES]))
            scores=np.array([[r["reward"] for r in records] for records in cases])
            successes=np.array([[r["success"] for r in records] for records in cases],float)
            fitness=.6*scores.mean(0)+.4*scores.min(0)+successes.mean(0)
            elite=fitness.argsort()[-max(2,args.population//3):]
            k=int(elite[-1])
            if fitness[k]>best_score:
                best_score=float(fitness[k]);best=actions[k].copy()
                save(args.out/"teacher.json",dict(method="cross_entropy_episodic_policy_search",
                     seed=args.seed,parameters=dict(zip(NAMES,best)),generation=iteration+1,
                     train_cases=TRAIN_CASES,train_results=[rs[k] for rs in cases],fitness=best_score))
            mean=actions[elite].mean(0)
            sigma=np.maximum(actions[elite].std(0),[.004,.007,.003])
            history.append(dict(generation=iteration+1,actions=actions.tolist(),
                                fitness=fitness.tolist(),results_by_case=cases))
            save(args.out/"training_log.json",history)
            print(f"generation {iteration+1}: best fitness {best_score:.3f}; "
                  f"generation winner {int(successes[:,k].sum())}/{len(cases)}",flush=True)
    select_deployment(args.out,history,args.seed)


if __name__=="__main__":main()
