"""Count when post-drop control can affect first contact, separately from contact duration."""
from pathlib import Path
import json
import sys

import numpy as np

from .night_ledger import read, digest


def compare(data, times):
    wrist,chassis,tipped,steps,q = [data[k] for k in (
        "wrist_end_N","chassis_hit_50hz","tipped","steps","qpos")]
    rows = []
    for i, start in times:
        n = int(steps[i])
        if not 0<start<n:
            raise ValueError("Expected an in-episode alarm")
        travel_mm = None
        if n-start>=10:
            travel_mm = float(1.e3*np.linalg.norm(np.diff(q[n-11:n,i,:2],axis=0),axis=1).sum())
        row = dict(after=n-start, final_200ms_mm=travel_mm)
        for key,values in (("wrist",wrist),("chassis",chassis),("tipped",tipped)):
            event = np.flatnonzero(values[:n,i]>0)
            row[key] = dict(first=int(event[0]) if len(event) else None,
                            ticks=int((event>=start).sum()))
        rows.append(row)
    return rows


def collect(root,job):
    path = root/job
    review = read(root/(job+"-recheck.json"))
    if (read(root/(job+"-end.json")).get("result")!="exit_panel_recorded"
            or review["original"]!=digest(path/"result.json") or review["test"]!="sealed"):
        raise ValueError("Use closed and rechecked ground studies only")
    report = read(path/"result.json")
    alarms = read(path/"ground-alarms.json")
    samples = read(path/"pairings.json")
    if (len(samples)!=report["alarms"] or sorted(p["source"] for p in samples)
            !=[i for i,a in enumerate(alarms) if a["alarm"] is not None]):
        raise ValueError("Mismatched alarm population")
    with np.load(path/"ground.npz") as z:
        before = compare(z,[(p["source"],p["alarm"]) for p in samples])
    arms = {"original":before,"F":[],"Frepeat":[],"exit":[]}
    for file in dict.fromkeys(p["file"] for p in samples):
        selected = [p for p in samples if p["file"]==file]
        if selected!=samples[len(arms["exit"]):len(arms["exit"])+len(selected)]:
            raise ValueError("Invalid replay order")
        times = [(p["lane"]+i,p["alarm"]) for p in selected for i in (-2,-1,0)]
        with np.load(path/(file+".npz")) as z:
            if any(z["source"][p["lane"]+i]!=p["source"] or z["branch_frame"][p["lane"]+i]!=p["alarm"]
                   for p in selected for i in (-2,-1,0)):
                raise ValueError("Branch mismatch")
            values = compare(z,times)
        for i,k in enumerate(("F","Frepeat","exit")):
            arms[k] += values[i::3]
    refs = ("original","F","Frepeat")
    result = {}
    for name in ("wrist","chassis","tipped"):
        for i,p in enumerate(samples):
            if [arms[k][i][name]["first"] for k in refs]!=p["event_times"][name]:
                raise ValueError("Incorrect first contact")
        first = [r for r in samples if r["event_times"][name][0] is not None]
        late = [p["source"] for p in first if p["event_times"][name][0]>p["alarm"]]
        totals = {k:sum(r[name]["ticks"] for r in v) for k,v in arms.items()}
        scenes = {k:sum(r[name]["ticks"]>0 for r in v) for k,v in arms.items()}
        reduced,added = [],[]
        for i,p in enumerate(samples):
            control = [arms[k][i][name]["ticks"] for k in refs]
            after = arms["exit"][i][name]["ticks"]
            if after<min(control):
                reduced.append(p["source"])
            if after>max(control):
                added.append(p["source"])
        result[name] = dict(total=len(first),after=late,ticks=totals,affected=scenes,
                            shorter=reduced,longer=added)
    lag = [p["alarm"]-alarms[p["source"]]["drop"] for p in samples if p["original_drop"]]
    latest = {k:[r["final_200ms_mm"] for r in v if r["final_200ms_mm"] is not None]
              for k,v in arms.items()}
    travel = {k:dict(n=len(v),median_mm=float(np.median(v)),above_2mm=sum(x>2. for x in v))
              for k,v in latest.items()}
    return dict(source=digest(path/"result.json"),check=digest(root/(job+"-recheck.json")),
            missed=[i for i,v in enumerate(alarms) if v["drop"] is not None and v["alarm"] is None],
            not_stopped=[p["source"] for p in samples if p["remains"]],
            lag=np.quantile(lag,[0,.5,.9,1.]).tolist(),events=result,final_200ms=travel,
            shorter_path={k:sum(p["travel_m"]["exit"]<p["travel_m"][k] for p in samples) for k in refs})


if __name__=="__main__":
    root = Path(sys.argv[1])
    jobs = sys.argv[2:]
    for job in jobs:
        out = root/(job+"-opportunity.json")
        report = collect(root,job)
        with out.open("x",encoding="utf8") as f:
            json.dump(dict(version="3.3.5-D1.2",role="post_hoc",test="sealed",
                           code=digest(Path(__file__)),**report),f,indent=2,allow_nan=False)
        for k,v in report["events"].items():
            print(k,v["total"],v["after"],v["ticks"],v["affected"],len(v["shorter"]),len(v["longer"]))
        print(report["lag"],report["missed"],report["not_stopped"],report["shorter_path"],report["final_200ms"])
