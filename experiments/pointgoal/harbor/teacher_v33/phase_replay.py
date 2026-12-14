"""P6 diagnostic in the four training pools, using the actual detected observation.

Each pool is predicted without fitting on any of its rows. Compare both methods
to the original physical reference in two time coordinates. No policy feedback
or physics re-simulation, hence never claim a successful lift here.
"""
from pathlib import Path
import sys

import numpy as np
import torch

from harbor.pointgoal.core import sha
from . import phase_profiles as pp, phase_measure as pm
from .evidence import read,save
from .learn import load


def predict(table,sensor,conditioned):
    if not conditioned:
        return table["average"][None,pm.WARM+1:].expand(len(sensor),-1,-1)
    basis = pp.basis(sensor,False)
    return (basis@table["grasp"].transpose(0,1).flatten(1)).reshape(-1,pm.HORIZON,12)


def slew(reference,start,rates):
    log = []
    step = rates*.02
    for target in reference.unbind(1):
        start = start+(target-start).clamp(-step,step)
        log.append(start)
    return torch.stack(log,1)


def statistics(predicted,reference,mask):
    if not torch.isfinite(predicted).all() or not mask.any():
        raise ValueError("Invalid prediction or empty time span")
    error = (predicted-reference).abs()[mask]
    return dict(n=len(error),mean_rad=float(error.mean()),peak_rad=float(error.max()),
                joint_mae_rad=error.mean(0).tolist())


def pool(root, name, facts, table, examples):
    path = root/name
    info = read(path/"lift.json")
    raw = load(path/"lift.pt")
    src, rows, stop, triggered, length, held = [],[],[],[],[],[]
    for i,(e,log) in enumerate(zip(facts["entries"],info["index"],strict=True)):
        if log["source"]!=e["source"] or log["length"]!=e["n"]:
            raise ValueError("Changed prefix sequence")
        if e["first"]<0:
            continue
        src.append(e["source"])
        rows.append(log["offset"]+e["first"])
        stop.append(e["stop"])
        triggered.append(e["first"])
        length.append(e["n"])
        held.append(i)
    sensor = pm.measure(raw[rows,:1536].reshape(-1,2,128,6))
    if not pm.near(sensor).all():
        raise ValueError("Trigger could not be reproduced")
    del raw
    start = np.array(triggered)
    src = np.array(src)
    ticks = start[:,None]+np.arange(pm.HORIZON)[None,:]
    mask = torch.from_numpy(ticks<np.array(length)[:,None])
    with np.load(path/"ground.npz") as z:
        ctrl = z["ctrl"][:,:,2:]
        ref = torch.from_numpy(ctrl[np.minimum(ticks,np.array(length)[:,None]-1),src[:,None]])
        pre = torch.from_numpy(ctrl[start-1,src])
        aligned = examples["y"][held,pm.WARM+1:]
        if not np.array_equal(ctrl[np.array(stop)[:,None]+np.arange(pm.HORIZON),src[:,None]],aligned.numpy()):
            raise ValueError("Changed targets")
    rates = torch.tensor(read(root/pm.fm.prefix_audit.CHECKS/(name+".json"))["rates"])
    outcomes = {}
    for key in ("average","conditioned"):
        desired = predict(table,sensor,key=="conditioned")
        actual = slew(desired,pre,rates)
        outcomes[key] = dict(time_aligned=statistics(desired,aligned,torch.ones_like(mask)),
                             executed_timing=statistics(actual,ref,mask))
    return dict(eligible=len(src),missed=len(facts["entries"])-len(src),truncated=int((~mask.all(1)).sum()),
                sources=src.tolist(),triggered=triggered,results=outcomes)


def run(root):
    dest = root/"phase-replay.json"
    if dest.exists():
        raise ValueError("Recheck already recorded")
    _,report = pp.validate(root)
    items,_ = pp.verified(root)
    facts = read(root/pm.CACHE/"verified.json")["jobs"]
    results = {}
    for name in items:
        table = pp.fit([v for k,v in items.items() if k!=name])
        record = pool(root,name,facts[name],table,items[name])
        results[name] = record
        print(name,record["eligible"],record["missed"],record["truncated"],
              {k:[v["time_aligned"]["mean_rad"],v["executed_timing"]["mean_rad"]]
               for k,v in record["results"].items()},flush=True)
    save(dest,dict(version=pm.VERSION,role="offline_diagnostic",test="sealed",jobs=results,
                   source=report["inputs"],analysis=sha(Path(__file__)),impl=sha(Path(pp.__file__)),
                   supervised_updates=0,ppo_updates=0))


if __name__=="__main__":
    torch.set_num_threads(2)
    run(Path(sys.argv[1]))
