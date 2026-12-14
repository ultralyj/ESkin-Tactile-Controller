"""Post-hoc kinematics of verified training examples. No policy inputs or tuning."""
from pathlib import Path
import json
import sys

import numpy as np
import torch

from harbor.pointgoal.evaluation import _angle_deg
from tacdex.cloud import transform, errors
from . import transport_gate_points as gate
from .night_ledger import digest,read


def base_rotation(wxyz):
    q = np.asarray(wxyz,dtype=np.float64)
    lengths = np.linalg.norm(q,axis=1)
    if not np.isfinite(q).all() or np.max(np.abs(lengths-1.)) > 1.e-4:
        raise ValueError("Non-unit base quaternion")
    w,x,y,z = (q/lengths[:,None]).T
    return np.stack((1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),
                     2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),
                     2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)),1).reshape(-1,3,3)


def as_rigid(begin, end, obj):
    delta = base_rotation(end[:,3:7])@base_rotation(begin[:,3:7]).transpose(0,2,1)
    xyz = (delta@(obj[:,:3]-begin[:,:3])[:,:,None])[:,:,0]+end[:,:3]
    rot = delta@obj[:,3:].reshape(-1,3,3)
    return np.concatenate((xyz, rot.reshape(-1,9)),1)


def score(points,goal,obj):
    box = torch.tensor(obj,dtype=torch.float64)
    world = transform(torch.tensor(points,dtype=box.dtype),box[:,:3],box[:,3:].reshape(-1,3,3))
    return errors(world,torch.tensor(goal,dtype=box.dtype),.1)[0].numpy()


def pool(path, report):
    entries = report["entries"]
    src = np.asarray([r["source"] for r in entries])
    stop = np.asarray([r["stop"] for r in entries])
    last = np.asarray([r["n"]-1 for r in entries])
    with np.load(path/"ground.npz") as z:
        q = z["qpos"][:,src,:7].astype(np.float64)
        poses = z["box_pose_50hz"][:,src].astype(np.float64)
        ptr = z["scoring_points"][src]
        goal = z["scoring_goal"][src]
        ctrl = z["ctrl"][:,src,2:]
        replay = z["error_m"][last,src]
        mx = z["initial_qpos"][src,:7]
        if not np.allclose(mx,np.array([0.,0.,.25,1.,0.,0.,0.]),atol=1.e-6):
            raise ValueError("Unexpected root layout")
    i = np.arange(len(entries))
    t0,t1 = stop+gate.pm.HORIZON-1,stop+gate.AGE-1
    final = poses[last,i]
    real = score(ptr,goal,final)
    np.testing.assert_allclose(real,replay,atol=2.e-5,rtol=0.)
    if (real>=.02).any() or (last<=t1).any() or ctrl.shape[-1]!=12:
        raise ValueError("Not a complete, successful teacher motion")
    results = [dict(source=int(j),pool=path.name,extra=entries[k]["extra"],
                    actual_m=float(real[k]),replay_error_m=float(abs(real[k]-replay[k])),
                    before_wheel_rad=float(np.abs(ctrl[t0[k]:t1[k]+1,k]-ctrl[t0[k],k]).max()))
               for k,j in enumerate(src)]
    for tag,at in (("hold128",t0),("hold145",t1)):
        forecast = as_rigid(q[at,i],q[last,i],poses[at,i])
        np.testing.assert_allclose(as_rigid(q[at,i],q[at,i],poses[at,i]),poses[at,i],atol=1.e-10)
        projected = score(ptr,goal,forecast)
        for k,start in enumerate(at):
            gap = final[k,:3]-forecast[k,:3]
            angle = _angle_deg(final[k,3:].reshape(3,3),forecast[k,3:].reshape(3,3),"box")
            change = np.abs(ctrl[start:last[k]+1,k]-ctrl[start,k]).max()
            results[k][tag]=dict(score_m=float(projected[k]),peak_arm_rad=float(change),
                          xy_m=float(np.linalg.norm(gap[:2])),z_m=float(gap[2]),angle_deg=angle)
    return results


def summary(items):
    median = lambda v:float(np.median(v))
    out = dict(n=len(items),actual_m=median([r["actual_m"] for r in items]),
               before_wheel_rad=median([r["before_wheel_rad"] for r in items]),
               before_above_01=sum(r["before_wheel_rad"]>.1 for r in items),
               error_m=max(r["replay_error_m"] for r in items))
    for k in ("hold128","hold145"):
        rows = [r[k] for r in items]
        out[k] = dict(below_2cm=sum(r["score_m"]<.02 for r in rows),
                      above_01=sum(r["peak_arm_rad"]>.1 for r in rows),
                      abs_z_m=median([abs(r["z_m"]) for r in rows]),
                      **{f:median([r[f] for r in rows]) for f in rows[0]})
    return out


def run(root):
    check = root/gate.CHECK
    verified = read(check)
    if verified!=gate.inspect(root) or not verified["passed"]:
        raise ValueError("Changed demonstration source")
    rows = [v for name,report in verified["pools"].items() for v in pool(root/name,report)]
    groups = dict(all=summary(rows),original=summary([r for r in rows if not r["extra"]]),
                  recovered=summary([r for r in rows if r["extra"]]))
    data = dict(version="3.3.12-P9.3",test="sealed",role="training_geometry_only",
                code=digest(Path(__file__)),proof=digest(check),summary=groups,rows=rows)
    with (root/"teacher-carry-pose.json").open("x",encoding="utf8") as file:
        json.dump(data,file,indent=2,allow_nan=False)
    print(groups["all"])


if __name__=="__main__":
    torch.set_num_threads(2)
    run(Path(sys.argv[1]))
