"""Read-only measurement of lift continuity across closed point-controller panels.

Never change the primary score or later stages of a panel. All tests compare
against the logged 50 Hz per-case score without re-simulating.
"""
from pathlib import Path
import json
import sys

import numpy as np

from .night_ledger import digest,read


STEPS = 25
TAGS = ("trigger","dual","supported","clean_start","stable","stable_750","held_clean",
        "still_supported","success","success_5cm","clean_carry","dropped","tipped","wrist","chassis")


def stamp(mask):
    return np.where(mask.any(0),mask.argmax(0),-1)


def windows(valid):
    if valid.ndim!=2 or valid.dtype!=np.bool_:
        raise ValueError("Expected [time,case] booleans")
    streak = np.zeros(valid.shape[1],np.int32)
    peak = np.zeros_like(streak)
    first = np.full_like(streak,-1)
    for i,v in enumerate(valid):
        streak = np.where(v,streak+1,0)
        peak = np.maximum(peak,streak)
        first = np.where((streak==STEPS)&(first<0),i,first)
    return first,peak


def measure(z,rows,trigger):
    n = len(rows)
    if (len(trigger)!=n or [r["case"] for r in rows]!=list(range(n))
            or [r["task"] for r in rows]!=z["task"].tolist()
            or z["load_groups"][:4].tolist()!=["left_forearm","right_forearm","left_upper","right_upper"]):
        raise ValueError("Cases or arm grouping changed")
    arms = z["armor_impulse_Ns"]
    steps = z["steps"]
    height = z["height_m"]
    if steps.min()<1 or steps.max()>len(arms) or height.shape!=(len(arms),n):
        raise ValueError("Bad sample duration")
    live = np.arange(len(arms))[:,None]<steps
    side = arms[:,:,:2]+arms[:,:,2:4]
    dual = (side[:,:,:,0]>2.e-5).all(2) & live
    supported = dual & (side[:,:,:,1]>0).all(2) & (height>.05)
    was_high = np.maximum.accumulate((height>.05)&live,axis=0)
    landed = was_high & (height<.012)
    contact = arms[:,:,z["load_groups"].tolist().index("ground"),0]>0
    landed[1:] |= was_high[:-1] & contact[1:]
    risk = ((z["chassis_hit_50hz"]>0) | (z["wrist_end_N"]>0)
            | z["dropped"].astype(bool) | z["tipped"].astype(bool))
    good = live & ~np.maximum.accumulate(landed|risk,axis=0)
    ok = supported & good
    stable,longest = windows(ok)
    events = dict(dual=stamp(dual),support=stamp(supported),clean=stamp(ok),stable=stable,
                  bad=stamp(live & (landed|risk)),trigger=np.array(trigger),duration=longest)
    signals = dict(trigger=np.array(trigger)>=0,dual=dual.any(0),supported=supported.any(0),
           clean_start=ok.any(0),stable=stable>=0,stable_750=(stable>=0)&(stable<750),
           held_clean=(stable>=0)&good[steps-1,np.arange(n)],
           still_supported=(stable>=0)&ok[steps-1,np.arange(n)])
    for k in ("success","success_5cm","clean_carry","dropped","tipped","wrist","chassis"):
        signals[k] = np.array([bool(v[k]) for v in rows])
    for metric,mask in (("wrist",z["wrist_end_N"]>0),("dropped",z["dropped"]>0),
                        ("chassis",z["chassis_hit_50hz"]>0),("tipped",z["tipped"]>0)):
        if not np.array_equal(signals[metric],(mask&live).any(0)):
            raise ValueError("Event differs from policy review")
    if not np.array_equal(signals["supported"],[v["grasp_lifted"] for v in rows]):
        raise ValueError("Lift definition differs from policy review")
    if set(signals)!=set(TAGS) or ((np.array(trigger)>=steps)|(np.array(trigger)<-1)).any():
        raise ValueError("Unsupported indicator or invalid trigger")
    totals = {}
    tasks = z["task"]
    for label in ("all","Lift","Air","Ground"):
        choose = np.ones_like(steps,dtype=bool) if label=="all" else tasks==label
        totals[label] = dict(n=int(choose.sum()),**{k:int((flags & choose).sum())
                             for k,flags in signals.items()})
    return dict(counts=totals,ticks={k:v.tolist() for k,v in events.items()},
                cases={k:np.flatnonzero(v).tolist() for k,v in signals.items()})


def examine(root,job):
    dest = root/"support-audits"
    dest.mkdir(exist_ok=True)
    out = dest/(job+".json")
    if (out.exists() or job not in {"bc02","bc03","bc04","bc05","bc06","bc07","bc08","bc09","bc10"}
            or read(root/(job+"-end.json"))["stage"]!="finished"):
        raise ValueError("Unrecognized, unfinished or repeated study")
    folder = root/job
    summary = read(folder/"result.json")
    if summary["test"]!="sealed" or summary["ppo_updates"]:
        raise ValueError("Unexpected controller or split")
    result = {}
    for name,original in summary["ground"].items():
        path = folder/(name+".npz")
        rows = read(path.with_suffix(".json"))
        item = summary.get("timing",{}).get(name)
        trigger = item["first"] if item else [-1]*len(rows)
        with np.load(path) as z:
            if len(rows)!=96 or str(z["split"])!="dev":
                raise ValueError("Use a complete development panel")
            observed = measure(z,rows,trigger)
        total = observed["counts"]["all"]
        if any(total[k]!=original["all"][k] for k in ("success","clean_carry","dropped","wrist","chassis","tipped")):
            raise ValueError("Summary changed")
        result[name] = dict(hash=digest(path),scores=digest(path.with_suffix(".json")),**observed)
        print(name,*[total[k] for k in TAGS])
    doc = dict(version="3.3.11",job=job,study=digest(folder/"result.json"),code=digest(Path(__file__)),
               role="descriptive_only",test="sealed",hz=50,continuous=STEPS,results=result)
    with out.open("x",encoding="utf8") as f:
        json.dump(doc,f,ensure_ascii=False,allow_nan=False,indent=2)


if __name__=="__main__":
    root,*jobs = sys.argv[1:]
    for job in jobs:
        examine(Path(root),job)
