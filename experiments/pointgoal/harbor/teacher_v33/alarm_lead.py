"""Replay point bottom traces against incident clocks. Never calls a controller."""
from pathlib import Path
import json
import sys

import numpy as np

from .night_ledger import read, digest


def first(mask):
    return np.where(mask.any(0),mask.argmax(0),-1)


def alarms(clouds,steps):
    # Inputs have already been reduced to current and target point minima at action time.
    if (clouds.ndim!=3 or clouds.shape[2]!=2 or steps.shape!=(clouds.shape[1],)
            or (steps<1).any() or (steps>len(clouds)).any()):
        raise ValueError("Incomplete depth measurements")
    a,b = clouds.transpose(2,0,1)
    live = np.arange(len(clouds))[:,None]<steps
    if not np.isfinite(clouds[live]).all():
        raise ValueError("Nonfinite depth sample")
    high = np.zeros_like(steps)
    seen = np.zeros(len(steps),bool)
    old,early = np.zeros_like(live),np.zeros_like(live)
    for t in range(len(clouds)):
        eligible = live[t] & (b[t]>.08)
        high = np.where(eligible & (a[t]>.09),high+1,0)
        seen |= high>=5
        old[t] = seen & eligible & (a[t]<.035)
        if t>=5:
            early[t] = seen & eligible & (a[t]<.09) & ((a[t-5]-a[t])>=.02)
    def confirmed(trace):
        state = np.zeros_like(trace)
        state[1:] = trace[1:] & trace[:-1]
        return first(state)
    return confirmed(old),confirmed(early)


def compare(t,fall,risk,success):
    hit = t>=0
    lost = fall>=0
    valid = hit & lost
    lead = fall-t
    false = np.flatnonzero(hit & ~lost)
    affected = np.flatnonzero(hit & success)
    return dict(total=int(hit.sum()),on_drop=int(valid.sum()),nondrop=int((~lost).sum()),
            false_alarm=false.tolist(),affected_success=affected.tolist(),
            before=int((valid & (lead>=1)).sum()),at=int((valid & (lead==0)).sum()),
            after=int((valid & (lead<0)).sum()),at_least_5=int((valid & (lead>=5)).sum()),
            lead_quantile=np.quantile(lead[valid],[0.,.1,.5,.9,1.]).tolist() if valid.any() else [],
            first_contact={k:dict(total=int((v>=0).sum()),before=int((hit & (v>t)).sum()),
                                at_least_5=int((hit & (v>=t+5)).sum())) for k,v in risk.items()},
            low_false=bool(not len(affected) and len(false)<=.01*(~lost).sum()))


def inspect(root,job):
    path = root/job
    proof = read(root/(job+"-recheck.json"))
    if (read(root/(job+"-end.json")).get("result")!="exit_panel_recorded"
            or proof["original"]!=digest(path/"result.json")
            or read(path/"spec.json")["split"]!="train"):
        raise ValueError("Expected audited training case")
    recorded = read(path/"ground-alarms.json")
    with np.load(path/"ground.npz") as z:
        steps = z["steps"]
        height = np.load(path/"ground-height.npy")
        if len(steps)!=512 or len(recorded)!=len(steps):
            raise ValueError("Unbalanced trial")
        now,new = alarms(height,steps)
        live = np.arange(len(height))[:,None]<steps
        drop = first(live & (z["dropped"]>0))
        risk = {k:first(live & (z[name]>0)) for k,name in
                (("wrist","wrist_end_N"),("chassis","chassis_hit_50hz"),("tipped","tipped"))}
    success = np.array([r["success"] for r in read(path/"ground.json")])
    for k,v in (("alarm",now),("drop",drop)):
        if [int(n) if n>=0 else None for n in v]!=[r[k] for r in recorded]:
            raise ValueError("Changed control event "+k)
    return dict(n=len(steps),dropped=int((drop>=0).sum()),original=compare(now,drop,risk,success),
                proposal=compare(new,drop,risk,success),early_tick=new.tolist(),
                source=digest(path/"ground-height.npy"),ref=digest(path/"ground.npz"))


if __name__=="__main__":
    root = Path(sys.argv[1])
    result = {k:inspect(root,k) for k in ("fall01","fall02")}
    for k,r in result.items():
        print(k,r["dropped"],r["proposal"])
    obj = dict(version="3.3.5-D1.3",test="sealed",role="training_timing_only",
               code=digest(Path(__file__)),cases=result)
    with (root/"exit-lead.json").open("x",encoding="utf8") as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
