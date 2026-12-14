"""v3.5.5. Summarise audited common pools only, including failures in denominators."""
from collections import Counter
import argparse
from .check import ROOT, read
from .watch import write


def audit_exposure(path,rows):
    import numpy as np
    with np.load(path,allow_pickle=False) as z:
        active = np.arange(1000)[:,None]<z["steps"]
        raised = z["height_m"]>.05
        span = np.cumsum(raised,axis=0)>0
        denom = active & span & z["fresh"]
        a = z["armor_impulse_Ns"]
        load = a[:,:,:2]+a[:,:,2:4]
        good = ((load[:,:,:,0]>2e-5)&(load[:,:,:,1]>0)&(z["forearm_N"]>0)).all(2)
        count = (denom & raised & good).sum(0)
        total = denom.sum(0)
        history = np.zeros_like(span)
        history[1:] = span[:-1]
        history &= active
        impact = (history & z["feedback_effect"]).sum(0)
        for key,array in (("samples",total),("both",count),("after_lift_ticks",history.sum(0)),
                          ("after_lift_actions",impact)):
            if not np.array_equal(array,[r[key] for r in rows]):
                raise ValueError(f"{path}: {key} differs from raw data")


def report(root):
    complete = read(root/"complete.json")
    seeds = complete["completed"]
    modes = complete["config"]["modes"]
    if not seeds or len(set(seeds))!=len(seeds):
        raise ValueError("no complete pools or duplicates")
    totals = {k:Counter() for k in modes}
    contrasts = Counter()
    for seed in seeds:
        static = set()
        pool = {}
        for mode in modes:
            prefix = f"{seed}-{mode}"
            audit = read(root/(prefix+"-audit.json"))
            static.add(audit["static"])
            data = read(root/(prefix+".json"))
            rows = data["rows"]
            if len(rows)!=128 or [r["case"] for r in rows]!=list(range(128)):
                raise ValueError("incomplete or unordered cases")
            audit_exposure(root/(prefix+".npz"),rows)
            pool[mode] = rows
            for r in rows:
                counter = totals[mode]
                counter["n"] += 1
                counter["after_lift_ticks"] += r["after_lift_ticks"]
                counter["after_lift_actions"] += r["after_lift_actions"]
                for k in ("settled","clean","first","loaded","chassis","wrist","tipped","dropped",
                          "landed","regrasp","acted","sensed_actions","any_bilateral","both",
                          "samples","skin80","joint","joint_feedback"):
                    counter[k] += int(r[k])
                if not 0<=r["both"]<=r["samples"] or r["dual"]!=r["both"]:
                    raise ValueError("invalid sensor count")
                cover = r["both"]/max(1,r["samples"])
                if (cover>=.8)!=r["skin80"] or r["joint"]!=(r["settled"] and cover>=.8):
                    raise ValueError("inconsistent joint gate")
                counter["skin_sum"] += cover
        if len(static)!=1:
            raise ValueError("unmatched evaluation cases")
        for ref in ("F","again","zero"):
            for r,b in zip(pool["candidate"],pool[ref]):
                for label in ("settled","skin80","joint"):
                    contrasts[ref+"_"+label+"_gained"] += int(r[label] and not b[label])
                    contrasts[ref+"_"+label+"_lost"] += int(b[label] and not r[label])
        for r,b in zip(pool["F"],pool["again"]):
            contrasts["F_repeat_settled_disagree"] += int(r["settled"]!=b["settled"])
    for v in totals.values():
        v["coverage"] = v["both"]/max(1,v["samples"])
        v["mean_skin"] = v.pop("skin_sum")/v["n"]
        v["after_lift_action_rate"] = v["after_lift_actions"]/max(1,v["after_lift_ticks"])
        v["full_rate"] = v["settled"]/v["n"]
        v["joint_rate"] = v["joint"]/v["n"]
    return dict(version="3.5.5",heads=complete["config"]["heads"],seeds=seeds,
                totals=totals,paired=contrasts,all_cases_pass=totals["candidate"]["joint_rate"]==1)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("name",choices=["pilot","final"])
    path=ROOT/cli.parse_args().name
    result=report(path)
    write(path/"summary.json",result)
    print(result)
