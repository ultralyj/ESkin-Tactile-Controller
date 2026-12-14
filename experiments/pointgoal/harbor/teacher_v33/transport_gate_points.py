"""3.3.12-P9. Teacher motion gate, using only separately verified full training pools."""
from pathlib import Path
import sys

import numpy as np
import torch

from harbor.pointgoal import core
from . import full_targets as full, phase_measure as pm
from .evidence import read,save


VERSION = "3.3.12-P9"
AGE = 145
METRES = .10
CHECK = "motion-calibration.json"


def eligible(count,start_ok,moved,large):
    return count>=15 and large>0 and start_ok>=.95*count and moved>=.95*large


def measure(wheels,pose,q,goal):
    stop = pm.stopped(wheels)
    t = stop+pm.HORIZON
    if (stop<pm.WARM or len(wheels)!=len(pose) or len(q)!=len(pose) or t>=len(pose)
            or not np.isfinite(pose).all() or not np.isfinite(q).all() or not np.isfinite(goal).all()):
        raise ValueError("Missing motion window")
    starts = np.flatnonzero((np.abs(wheels[stop:])>.01).any(1))
    first = int(starts[0]) if len(starts) else -1
    old,new = np.linalg.norm(pose[[t-1,-1],:2]-goal[:2],axis=1)
    travel = np.linalg.norm(q[t:,:2]-q[t-1,:2],axis=1).max()
    dot = np.abs(q[t:,3:7]@q[t-1,3:7])
    turn = 2.*np.arccos(dot.clip(0.,1.)).max()
    real = bool(travel>.01 or turn>.01)
    return dict(stop=stop,first=first,moving=real,travel_m=float(travel),turn_rad=float(turn),
                start_m=float(old),end_m=float(new),half=bool(real and new<=old*.5),
                rows=max(0,len(pose)-stop-AGE))


def collect(root,name):
    path = root/name
    check = root/full.CHECKS/(name+".json")
    audit = read(check)
    doc = read(path/"summary.json")
    end = read(root/(name+"-end.json"))
    if (name not in full.collect.JOBS or end["result"]!="verified_paired_demos"
            or audit["job"]!=name or audit["test"]!="sealed" or audit["checker"]!=core.sha(Path(full.__file__))
            or audit["report_sha"]!=core.sha(path/"summary.json") or doc["role"]!="paired_full_training"
            or doc["test"]!="sealed" or audit["seed"]!=doc["seed"] or audit["sources"]!=doc["accepted"]
            or doc["code"]!=core.sha(Path(full.collect.__file__))
            or any(core.sha(path/file)!=doc["evidence"][file]
                   for file in ("index.json","ground.npz","ground.json","examples.pt"))):
        raise ValueError("Invalid full demonstration gate")
    rows = read(path/"index.json")
    labels = read(path/"ground.json")
    result = []
    offset = 0
    if [e["source"] for e in rows]!=audit["sources"] or len(set(audit["sources"]))!=len(rows):
        raise ValueError("Mismatched episodes")
    with np.load(path/"ground.npz") as z:
        wheels,pose,q = z["applied_action_50hz"][:,:,12:],z["box_pose_50hz"],z["qpos"]
        goal,steps = z["goal"],z["steps"]
        for row in rows:
            j = row["source"]
            n = row["count"]
            if (not labels[j]["clean_carry"] or row["offset"]!=offset or n!=steps[j]
                    or n!=row["steps"] or row["seed"]!=audit["seed"]
                    or (j in audit["active"])!=bool(row["mode"])):
                raise ValueError("Incomplete or unapproved supervision")
            report = measure(wheels[:n,j],pose[:n,j],q[:n,j],goal[j])
            result.append(dict(source=j,extra=bool(row["mode"]),offset=offset,n=n,**report))
            offset += n
    start = sum(140<=r["first"]<=150 for r in result)
    large = sum(r["start_m"]>=METRES for r in result)
    moved = sum(r["start_m"]>=METRES and r["half"] for r in result)
    return dict(seed=doc["seed"],checker=core.sha(check),count=len(result),start=start,large=large,
            moved=moved,passed=eligible(len(result),start,moved,large),entries=result,
            movement_frames=sum(r["rows"] for r in result))

def inspect(root):
    results = {k:collect(root,k) for k in full.collect.JOBS}
    if len({e["seed"] for e in results.values()})!=4:
        raise ValueError("Reused training seed")
    return dict(version=VERSION,test="sealed",role="train_only",window=AGE,pools=results,
            passed=all(r["passed"] for r in results.values()),code=core.sha(Path(__file__)))


if __name__=="__main__":
    torch.set_num_threads(2)
    base = Path(sys.argv[1])
    if (base/CHECK).exists():
        raise ValueError("Motion gate already recorded")
    evidence = inspect(base)
    save(base/CHECK,evidence)
    for k,v in evidence["pools"].items():
        print(k,{name:value for name,value in v.items() if name not in ("entries","checker")})
