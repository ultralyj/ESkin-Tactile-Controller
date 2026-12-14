"""v2.2.2 paired case diagnostics. No rollout is sampled beyond its first terminal frame."""
import csv
import json
from pathlib import Path
import sys

import numpy as np


def cases(root, tag):
    rows = json.loads((root/(tag+".json")).read_text())
    with np.load(root/(tag+".npz")) as d, np.load(root/(tag+"-effect.npz")) as e:
        loads = d["armor_impulse_Ns"]
        arms = loads[:,:,:2]+loads[:,:,2:4]
        valid = e["valid"]
        contact = (arms[...,0] > 2e-5) & valid[:,:,None]
        dual = contact.all(-1)
        support = dual & (arms[...,1] > 0).all(-1) & (d["height_m"] > .05)
        dist = np.linalg.norm(d["qpos"][:,:,:2]-d["box_pose_50hz"][:,:,:2],axis=-1)
        diff = np.abs(e["diff"]).max(-1)
        route = np.abs(e["route"]).max(-1)
        drops = d["dropped"]
        for i,r in enumerate(rows):
            end = int(valid[:,i].sum())
            assert end==d["steps"][i]
            up = np.flatnonzero(support[:,i])
            down = np.flatnonzero(drops[:end,i])
            assert bool(up.size)==r["grasp_lifted"]
            active = diff[:end,i]
            yield dict(group=tag,case=i,task=r["task"],steps=end,
                       near_80cm=int(dist[:end,i].min()<=.80),
                       contact=int(contact[:,i].any()),dual=int(dual[:,i].any()),
                       lifted=int(up.size>0),fall_after=int(up.size>0 and down.size>0 and up[0]<down[0]),
                       success=int(r["success"]),near=int(r["success_5cm"]),
                       clean=int(r["clean_carry"]),best_cm=r["min_error_m"]*100,
                       chassis=int(r["chassis"]),wrist=int(r["wrist"]),
                       effect_frames=int((active>1e-5).sum()),
                       route_frames=int((route[:end,i]>1e-5).sum()),
                       supported=len(up),effect_supported=int((active[up]>1e-5).sum()),
                       effect_large=int((active[up]>.1).sum()),sum_peak_rad_s=float(active[up].sum()))


def summarize(rows):
    keys = ("near_80cm","contact","dual","lifted","fall_after","success","near","clean","chassis",
            "wrist","effect_frames","route_frames","supported","effect_supported","effect_large")
    data = {k:sum(r[k] for r in rows) for k in keys}
    data["cases"]=len(rows)
    data["best_cm"]=sum(r["best_cm"] for r in rows)/len(rows)
    data["mean_peak_supported_rad_s"]=(sum(r["sum_peak_rad_s"] for r in rows)/data["supported"]
                                      if data["supported"] else None)
    return data


def main(root):
    report = json.loads((root/"summary.json").read_text())
    groups = {tag:list(cases(root,tag)) for tag in report}
    for tag,rows in groups.items():
        print(tag,[sum(r[k] for r in rows) for k in
                   ("near_80cm","contact","dual","lifted","fall_after","success","clean")])
    if len(groups)!=8:
        return
    results = {}
    with (root/"stages.csv").open("w",newline="",encoding="utf8") as f:
        writer = csv.DictWriter(f,fieldnames=list(groups["T0"][0]))
        writer.writeheader()
        for rows in groups.values():
            writer.writerows(rows)
    for mode in "ABC":
        groups[mode] = groups["303-"+mode]+groups["404-"+mode]
    for k,v in groups.items():
        results[k] = dict(all=summarize(v),Air=summarize([r for r in v if r["task"]=="Air"]))
    for mode in "ABC":
        print(mode,results[mode])
    rng = np.random.default_rng(222)
    for mode in "BC":
        paired = {}
        for outcome in ("success","clean","best_cm"):
            # Pair the two seeds at the same case, then resample cases within each task.
            delta = np.array([r[outcome]-a[outcome] for r,a in zip(groups[mode],groups["A"])]).reshape(2,96).mean(0)
            tasks = [1] if outcome=="clean" else [0,1,2]
            points = delta.reshape(32,3)[:,tasks]
            means = np.stack([x[rng.integers(0,32,(10000,32))].mean(1) for x in points.T]).mean(0)
            paired[outcome] = [float(points.mean()), *np.percentile(means,[2.5,97.5]).tolist()]
        results[mode+"-A"]=paired
        print(mode+"-A", paired)
    (root/"stages.json").write_text(json.dumps(results,indent=2,allow_nan=False),encoding="utf8")


if __name__=="__main__":
    main(Path(sys.argv[1]))
