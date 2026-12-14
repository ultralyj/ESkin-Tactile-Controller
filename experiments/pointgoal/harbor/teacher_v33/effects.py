"""3.3.0. Paired effect of actual interventions during the first load phase."""
import json
from pathlib import Path
import sys
import numpy as np


def measures(path):
    with np.load(path) as d:
        src, age, end = [d[k] for k in ("source","branch_frame","steps")]
        c = np.arange(len(src))
        if len(src)%6 or not (src==np.repeat(src[::6],6)).all():
            raise ValueError("Unpaired block")
        window = age[None,:] + np.arange(20,35)[:,None]
        at = window, c[None,:]
        arm = d["armor_impulse_Ns"][at]
        forces=(arm[:,:,:2]+arm[:,:,2:4])/.02
        rotation = d["box_pose_50hz"][at][...,3:].reshape(len(window),len(c),3,3)
        # Tilt from gravity, independent of world yaw.
        metrics = dict(weak_normal_N=forces[...,0].min(2),weak_up_N=forces[...,1].min(2),
                       clearance_mm=1000*d["height_m"][at], box_tilt_deg=np.degrees(
                           np.arccos(np.abs(rotation[...,2,2]).clip(0,1))),
                       yaw_abs=.8*np.abs(d["applied_action_50hz"][at][...,13]),
                       error_mm=1000*d["error_m"][at])
        valid=(window[-1]<end).reshape(-1,6)
        out={}
        for key, values in metrics.items():
            x=values.mean(0).reshape(-1,6)
            out[key] = np.where(valid & valid[:,:1], x-x[:,:1], np.nan)
    return out


def aggregate(pool):
    stages={(r["source"],r["age"]):r["stage"] for r in
            json.loads((pool/"states.json").read_text(encoding="utf8"))}
    approaches=[]
    groups=[]
    for p in sorted((pool/"search").glob("batch-*-1.npz")):
        if not p.with_suffix(".json").exists():
            continue
        f = p.with_name(p.name.replace("-1.npz","-0.npz"))
        a,b=measures(f),measures(p)
        rows=json.loads(p.with_suffix(".json").read_text(encoding="utf8"))
        groups.extend([stages[(r["source"],r["age"])] for r in rows[::6]])
        approaches.append({k:(a[k]+b[k])/2 for k in a})
    if not approaches:
        return {}
    out={}
    for phase,mask in (("first", np.array(groups)!="late"),("late", np.array(groups)=="late")):
        if not mask.any():
            continue
        out[phase]=dict(n=int(mask.sum()))
        for k in approaches[0]:
            vals=np.concatenate([r[k] for r in approaches],0)[mask,1:]
            out[phase][k] = np.nanmedian(vals,0).astype(float).round(4).tolist()
    return out


if __name__=="__main__":
    print(json.dumps(aggregate(Path(sys.argv[1]))))
