"""v1.0. Ex-post geometry only. No change to scores, actions or training."""
import json
import numpy as np
import torch

from .film_students import ROOT, OUT, KEYS
from .night_ledger import digest, read
from .transport_residuals import snapshots, OPTIONS


def audit(key,report,prior):
    file = ROOT/"bc10"/(key+".npz")
    assert digest(file)==report["timing"][key]["trace_sha"]
    t = report["support"][key]["ticks"]
    with np.load(file) as f:
        z = {name:f[name] for name in f.files}
    rows = []
    for j in prior["closer"]:
        end = t["bad"][j] if t["bad"][j]>=0 else int(z["steps"][j])
        start = t["support"][j]
        switch = t["trigger"][j]+report["plan"]["age"]
        assert 0<=start<end and 0<switch<end and z["task"][j]=="Air"
        impulses = z["armor_impulse_Ns"][:end,j]
        side = impulses[:,:2]+impulses[:,2:4]
        ok = (side[:,:,0]>2e-5).all(1)&(side[:,:,1]>0).all(1)&(z["height_m"][:end,j]>.05)
        valid = np.convolve(ok.astype(int),np.ones(25,int),"full")[:end]==25
        valid[:switch] = False
        d = np.linalg.norm(z["qpos"][:end,j,:2]-z["qpos"][switch-1,j,:2],axis=1)
        valid &= np.maximum.accumulate(np.where(np.arange(end)>=switch,d,0))>.005
        distance = np.linalg.norm(z["box_pose_50hz"][:end,j,:2]-z["goal"][j,:2],axis=1)
        half = int(np.flatnonzero(valid & (distance<=distance[start]*.5))[0])
        eligible = np.flatnonzero(valid & (np.arange(end)>=half))
        results = []
        for a in range(0,len(eligible),128):
            ticks = eligible[a:a+128]
            ids = np.full(len(ticks),j)
            pose = z["box_pose_50hz"][ticks,j]
            args = (z["scoring_points"][ids],z["scoring_goal"][ids],pose[:,:3],
                    pose[:,3:].reshape(-1,3,3),z["goal"][ids],z["rotation"][ids])
            results.append(snapshots(*(torch.from_numpy(x).double() for x in args)))
        scores = {k:np.concatenate([v[k] for v in results]) for k in OPTIONS}
        delta = float(abs(scores["actual"]-z["error_m"][eligible,j]).max())
        assert delta<2e-5 and scores["exact"].max()<1e-6
        arms = z["applied_action_50hz"][switch:,j,:12]
        assert np.all(arms==arms[0])
        drop = np.flatnonzero(z["dropped"][:,j])
        nearest = int(eligible[scores["actual"].argmin()])
        rows.append(dict(case=j,n=len(eligible),half_s=(half+1)/50,closest_valid_s=(nearest+1)/50,
                         drop_s=(int(drop[0])+1)/50 if len(drop) else None,
                         best_m={k:float(v.min()) for k,v in scores.items()},max_delta_m=delta))
    assert len(rows)==12
    return dict(n=len(rows),frames=sum(r["n"] for r in rows),
                later_drops=sum(r["drop_s"] is not None for r in rows),
                any_under_2cm={k:sum(r["best_m"][k]<.02 for r in rows) for k in OPTIONS},
                max_delta_m=max(r["max_delta_m"] for r in rows),rows=rows)


if __name__=="__main__":
    torch.set_num_threads(3)
    p = ROOT/"bc10/result.json"
    report = read(p)
    prior = read(ROOT/"bc10-recheck.json")
    assert prior["source"]==digest(p) and report["test"]=="sealed"
    out = {}
    for key in KEYS:
        out[key] = audit(key,report,prior["results"][key])
        print(key,{k:v for k,v in out[key].items() if k!="rows"},flush=True)
    with (OUT/"geometry.json").open("x",encoding="utf8") as f:
        json.dump(dict(version="1.0",role="offline_geometry_after_distance_halved",
                       source=prior["source"],results=out),f,indent=2,allow_nan=False)
