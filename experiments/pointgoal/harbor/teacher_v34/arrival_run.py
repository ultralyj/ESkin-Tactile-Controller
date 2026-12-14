"""3.4.2. Diagnostic continuation inside the original eight-hour budget."""
import argparse
from collections import Counter
from datetime import datetime
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from . import arrival as fork
from .arrival_eval import MODES, aggregate, choose, end_metrics
from .audit_night import digest, read, save, scene_hash


def analyze(direct, rows, trace, seed, result):
    merged = fork.splice(direct,trace)
    measured = fork.experiment.score(merged)
    extended = fork.panel._score(merged, ["Air"]*len(measured), "box")
    for j,r in enumerate(measured):
        i = int(trace["source"][j])
        name = fork.NAMES[int(trace["mode"][j])]
        first = int(trace["at"][j])
        fork.check(r["first"] and r["clean"] and rows[i]["clean"] and
                   merged["first_end"][j]==direct["first_end"][i], "prefix differs")
        baseline = rows[i]
        if i not in result:
            result[i] = dict(seed=seed,case=i,first_end=first,
                             original=dict(**baseline,tail=end_metrics(direct,i)), variants={})
        valid = trace["valid"][:,j]
        changed = np.flatnonzero(trace["effective"][:,j] & valid)
        effective = int(first+changed[0]+1) if len(changed) else None
        delta = np.abs(trace["ctrl"][:,j]-trace["reference_ctrl"][:,j])
        def effective_tick(sl):
            ticks = np.flatnonzero((delta[:,sl].max(1)>1e-5) & valid)
            return int(first+ticks[0]+1) if ticks.size else None
        wheels = effective_tick(slice(None,2))
        arms = effective_tick(slice(2,None))
        fork.check(min((v for v in (wheels,arms) if v is not None), default=None)==effective,
                   "inconsistent terminal actuator delta")
        r.update(case=i,lane=j,first_effective=effective,command_error=float(trace["command_error"][j]),
                 wheel_effective=wheels,arm_effective=arms,
                 effective_early=bool(effective is not None and effective <= r["end"]-25),
                 tail=end_metrics(merged,j))
        fork.check(r["settled"] == (r["tail"]["overlap_ticks"]==25 and
                   extended[j]["clean_carry"]), "settled window")
        if name=="F":
            fork.check(effective is None and r["intervention"]==0,"unexpected F correction")
        result[i]["variants"].setdefault(name,[]).append(r)


@torch.inference_mode()
def test_pool(env, actor, seed, parent, modes, deadline, expected_scene):
    start = time.monotonic()
    folder = parent/str(seed)
    folder.mkdir(exist_ok=False)
    rows,data,chosen,snap = fork.capture(env,actor,seed,folder,deadline)
    source_sha = digest(folder/"floor.npz")
    scene = scene_hash(data)
    fork.check(expected_scene is None or expected_scene==scene,"screen scene mismatch")
    skipped = Counter()
    for r in rows:
        if not r["clean"]:
            skipped["not_clean"] += 1
        elif not r["supported_at_hit"]:
            skipped["no_support"] += 1
        elif data["first_end"][r["case"]]==1000:
            skipped["no_tail"] += 1
    fork.check(len(chosen)+sum(skipped.values())==len(rows),"arrival accounting")
    result = {}
    if len(chosen):
        noise = fork.panel.clouds(torch.as_tensor(data["size"],device=env.device),seed+1)
        order = [k for k in fork.ORDER if k==0 or fork.NAMES[k] in modes]
        step = env.num_envs//len(order)
        for offset in range(0,len(chosen),step):
            ids = range(offset,min(len(chosen),offset+step))
            index = [i for i in ids for _ in order]
            trace = fork.simulate(env,actor,chosen,snap,noise,data,index,order*len(ids),deadline)
            name = f"branch-{offset}.npz"
            with (folder/name).open("xb") as f:
                np.savez(f,source_sha=source_sha,**trace)
            analyze(data,rows,trace,seed,result)
            for j in ids:
                result[chosen[j]]["archive"] = name
    fork.check(list(result)==chosen, "source ordering")
    output = dict(version=fork.VERSION,seed=seed,source_sha=source_sha,static=scene,
                  n=len(rows),eligible=len(chosen),
                  clean=sum(r["clean"] for r in rows),settled=sum(r["settled"] for r in rows),
                  skipped=dict(skipped),cases=list(result.values()),seconds=time.monotonic()-start)
    save(folder/"pool.json",output)
    return output


def run(root,dest):
    launch = read(root/"audit/launch.json")
    for k,v in launch["sha256"].items():
        fork.check(digest(Path(k))==v.lower(), f"launch source or weight changed: {k}")
    start = datetime.fromisoformat(launch["started_local"]).timestamp()
    night = read(root/"summary.json")
    fork.check(night["status"] in ("keep_F","review"),"wait for main search")
    hard_stop = start+8*3600-15*60
    deadline = time.monotonic()+hard_stop-time.time()
    fork.check(deadline>time.monotonic()+240, "insufficient diagnostic time")
    dest.mkdir(parents=True,exist_ok=False)
    seeds = [e["seed"] for e in night["stages"] if e["stage"]=="screen"]
    source = Path(__file__).resolve().parent
    files = ["ARRIVAL.md","arrival.py","arrival_eval.py","arrival_run.py","experiment.py","night.py"]
    report = dict(version=fork.VERSION,role="diagnostic only",status="running",seeds=seeds,
                  launch_sha=digest(root/"audit/launch.json"),main_sha=digest(root/"summary.json"),
                  test="sealed",updates=0,hashes={f:digest(source/f) for f in files},
                  time_limit=hard_stop,default="303-F")
    save(dest/"result.json",report)
    env,actor = fork.panel._model(128,434100)

    def stage(name,seeds,modes):
        outputs = []
        for seed in seeds:
            if deadline-time.monotonic() < 180 or shutil.disk_usage(dest).free < 8*2**30:
                break
            try:
                expected = (read(root/f"audit/batches/screen-{seed}-0-0.json")["static"]
                            if name=="paired" else None)
                entry = test_pool(env,actor,seed,dest,modes,deadline,expected)
            except TimeoutError:
                report["partial"] = seed
                break
            outputs.append(entry)
            stats = aggregate(outputs,modes)
            report[name] = stats
            report[name]["finished"] = [p["seed"] for p in outputs]
            save(dest/"result.json",report)
            print(name,seed,entry["eligible"],round(entry["seconds"],1),
                  {k:(v["settled"],v["gain"],v["lost"],len(v["incidents"]))
                   for k,v in stats["modes"].items()},flush=True)
        return choose(report[name]) if outputs and len(outputs)==len(seeds) else None

    pick = stage("paired",seeds,MODES)
    if pick:
        report["frozen"] = pick
        save(dest/"result.json",report)
        if stage("confirm",list(range(437100,437110)),[pick])==pick:
            report["candidate_for_review"] = pick
    report["status"] = "review" if "candidate_for_review" in report else "keep_F"
    report["finished_at"] = datetime.now().astimezone().isoformat()
    save(dest/"result.json",report)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("dest",type=Path)
    args = p.parse_args()
    run(args.root,args.dest)
