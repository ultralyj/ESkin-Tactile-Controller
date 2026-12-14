"""3.3.0. Diagnose timing with an approximate world parking pose from logged feedback."""
from pathlib import Path
import json
import sys
import numpy as np
import torch


def yaw_of(q):
    w,x,y,z = np.moveaxis(q[...,3:7],-1,0)
    return np.arctan2(2*(w*z+x*y), 1-2*(z*z+y*y))


def wrap(x):
    return np.arctan2(np.sin(x),np.cos(x))


def describe(root):
    states = json.loads((root/"states.json").read_text())
    first = [s for s in states if s["stage"]!="late"]
    rows = json.loads((root/"floor-0.json").read_text())
    bank = torch.load(root/"bank.pt", map_location="cpu", weights_only=True)
    with np.load(root/"floor-0.npz") as z:
        q,pose,act,arm,h,err,carry = [z[k] for k in ("qpos","box_pose_50hz","applied_action_50hz",
                          "armor_impulse_Ns","height_m","error_m","audit")]
    by_case = []
    for s in first:
        i,r,t = s["index"],s["source"],s["age"]
        row = rows[r]
        end = row["loss"] or int(round(row["seconds"]*50))
        if end<=t:
            continue
        w = slice(t-1,end),r
        p = q[w]
        head = yaw_of(p)
        ctx = bank["obs.context"][i].numpy()
        phi = ctx[29]+ctx[30]*np.pi+head[0]
        park = p[0,:2]+ctx[28]*np.array([np.sin(phi),-np.cos(phi)])
        distance = np.linalg.norm(park-p[:,:2],axis=1)
        angle = np.abs(wrap(head[0]+ctx[31]-head))
        force = (arm[w][:,:2]+arm[w][:,2:4])/.02
        norm = force[:,:,0].min(1)
        vertical = force[:,:,1].min(1)
        speed = np.abs(act[w][:,13])*.8
        on = np.flatnonzero(carry[w][:,19]>.5)
        trim = np.flatnonzero((distance<.09)&(carry[w][:,19]>.5)&(h[w]>.055))
        close = np.flatnonzero(distance<.14)
        b = int(np.argmin(err[w]))
        event = int(trim[0]) if len(trim) else None
        key = "clean" if row["clean_carry"] else ("dropped" if row["dropped"] else "other")
        by_case.append(dict(source=r,group=key, n=end-t, parking_m=distance.min(),
            initial_error=err[w][0], min_error=err[w][b], final_error=err[w][-1],
            trim=event is not None, close=bool(len(close)), carry=bool(len(on)),
            trim_to_end=None if event is None else (len(p)-event)*.02,
            trim_angle=None if event is None else angle[event],
            trim_error=None if event is None else err[w][event],
            trim_speed=None if event is None else speed[event],
            final_angle=angle[-1], final_distance=distance[-1],
            before_s=(len(p)-b)*.02, bottom_end=h[w][-1],
            force10=norm[-10:].mean(), vert10=vertical[-10:].mean(),
            fullturn=(speed>.75).mean(), turn10=speed[-10:].mean()))
    out={}
    sensors = bank["obs.skin"]
    truth = bank["obs.teacher"]
    out["sensors"] = dict(n=len(states), ready=int((sensors[:,42]>0).sum()),
                           any_taxel=int((sensors[:,:42].amax(1)>0).sum()),
                           both_taxel=int((sensors[:,:42].reshape(-1,2,21).amax(-1)>0).all(1).sum()),
                           both_forearm=int((truth[:,17:19]>0).all(1).sum()))
    for key in ("clean","dropped","other"):
        group=[a for a in by_case if a["group"]==key]
        out[key]=dict(n=len(group))
        if not group:
            continue
        for k in group[0]:
            if k in ("source","group","n"):
                continue
            seq=[a[k] for a in group if a[k] is not None]
            out[key][k]=sum(seq) if k in ("trim","carry","close") else round(float(np.median(seq)),4) if seq else None
        out[key]["late_align"]=sum(bool(a["trim_angle"] is not None and a["trim_angle"]>.3) for a in group)
    return out


if __name__=="__main__":
    print(json.dumps(describe(Path(sys.argv[1]))))
