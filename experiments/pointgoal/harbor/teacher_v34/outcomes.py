"""3.4.1-A2. Timing of incidents vs first changed action, pooled by scene.

Compare each candidate to both F runs. A difference preceding intervention
cannot be credited to it. A later difference is still not causal evidence.
"""
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .audit_night import F,R,RISKS,SCHEME,require,save,read


def first_ticks(mask):
    return np.where(mask.any(0),mask.argmax(0)+1,0)


def timing(path,doc,verified):
    with np.load(path.with_suffix(".npz")) as d:
        a = d["armor_impulse_Ns"]
        valid = np.arange(len(a))[:,None]<d["steps"]
        normals = a[:,:,:2,0]+a[:,:,2:4,0]
        dual = (normals>2e-5).all(2)
        age = np.arange(1,len(a)+1)[:,None]
        prev = np.maximum.accumulate(age*dual,axis=0)
        prior = np.zeros_like(prev)
        prior[1:] = prev[:-1]
        air = d["height_m"]>.05
        up = np.zeros_like(air)
        up[1:] = np.maximum.accumulate(air[:-1],axis=0)
        masks = dict(chassis=d["chassis_hit_50hz"],wrist=d["wrist_end_N"]>0,
                     tipped=d["tipped"],dropped=d["dropped"],
                     landed=(a[:,:,8,0]>0)&up,regrasp=dual & (prior>0) & (age-prior>5))
        starts = {k:first_ticks(valid&v) for k,v in masks.items()}
        changed = first_ticks(valid & d["changed"])
        starts["any"] = first_ticks(valid & np.logical_or.reduce(list(masks.values())))
        starts["loss"] = first_ticks(valid & (masks["dropped"]|masks["landed"]|masks["regrasp"]))
    for k in RISKS:
        require(np.array_equal(starts[k]>0,[r[k] for r in doc["rows"]]),f"event mismatch {k}")
    require(np.array_equal(changed,[r["changed_tick"] or 0 for r in verified["rows"]]),"change timing")
    return dict(version="3.4.1-A2",sha=verified["npz_sha"],changed=changed.tolist(),
                starts={k:v.tolist() for k,v in starts.items()})


def compare_events(a,b,c,seed):
    counts = Counter()
    entries = []
    for event,ts in c["starts"].items():
        base = a["starts"][event]
        repeat = b["starts"][event]
        for i,t in enumerate(ts):
            if not t:
                continue
            dc = c["changed"][i]
            group = "unchanged" if not dc else ("before" if t<dc else "at_or_after")
            counts[f"{event}_{group}"] += 1
            if not base[i] and not repeat[i]:
                counts[f"new_{event}_{group}"] += 1
                entries.append(dict(seed=seed,case=i,event=event,first_tick=t,changed_tick=dc or None))
    return counts,entries


def inspect(root):
    audit = root/"audit"
    done = {int(seed) for seed in read(audit/"cases.json")}
    groups = defaultdict(dict)
    for path in sorted((audit/"batches").glob("*.json")):
        m = SCHEME.fullmatch(path.stem)
        if not m or int(m[2]) not in done:
            continue
        stage,seed,mm,k = m.groups()
        meta = read(path)
        dest = audit/"timing"/path.name
        if dest.exists():
            events = read(dest)
            require(events["sha"]==meta["npz_sha"],"stale timing audit")
        else:
            events = timing(root/path.name,read(root/path.name),meta)
            save(dest,events)
        groups[stage,int(seed)][f"{mm}-{k}"] = events
    combined = defaultdict(lambda:defaultdict(Counter))
    cases = defaultdict(lambda:defaultdict(list))
    for (stage,seed),g in groups.items():
        require(F in g and R in g,"missing controls")
        for key,item in g.items():
            sums,examples = compare_events(g[F],g[R],item,seed)
            combined[stage][key].update(sums)
            cases[stage][key].extend(examples)
    save(audit/"timing.json",dict(version="3.4.1-A2",combined=combined,cases=cases))
    for stage,methods in combined.items():
        counts = sum((v for k,v in methods.items() if k not in (F,R)),Counter())
        print(stage, "new drops vs both: unchanged / before change / at or after",
              [counts["new_dropped_"+k] for k in ("unchanged","before","at_or_after")])


if __name__=="__main__":
    inspect(Path(sys.argv[1]))
