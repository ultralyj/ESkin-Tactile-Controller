"""CPU check for the point-student grip and continuation experiment."""
from pathlib import Path
import sys

import numpy as np
import torch

from harbor.pointgoal.core import sha
from . import phase_hold as h
from .evidence import read,save
from .learn import load


def geometry(data,record):
    # At control t, the physical measurements are from the end of t-1.
    # The sample for t is regenerated from the actual saved object-surface draw.
    source = record["source"].numpy()
    t = record["age"].numpy()
    box = data["box_pose_50hz"][t-1,source]
    q = data["qpos"][t-1,source]
    w,x,y,z = q[:,3:7].T
    yaw = np.arctan2(2*(w*z+x*y),1.-2.*(z*z+y*y))
    c,s = np.cos(yaw),np.sin(yaw)
    frame = np.zeros((len(q),3,3),np.float32)
    frame[:,0,0],frame[:,1,1],frame[:,2,2] = c,c,1.
    frame[:,0,1],frame[:,1,0] = -s,s
    points = record["noise"][t,source].numpy()
    current = points @ box[:,3:].reshape(-1,3,3).transpose(0,2,1)+box[:,None,:3]
    target = data["target_world"][source]
    raw = np.stack(((current-q[:,None,:3]) @ frame,(target-q[:,None,:3]) @ frame),1)
    saved = record["snapshot"]["obs.cloud"].numpy()[:,:,:,:3]
    error = np.abs(raw-saved).max(axis=(0,2,3))
    if not np.isfinite(error).all() or np.max(error)>1.e-5:
        raise ValueError(f"Observation history is not aligned: {error}")
    return error.tolist()


def validate(folder,seed):
    spec = read(folder/"source.json")
    result = read(folder/"result.json")
    start = read(folder/"timing.json")
    if (result["plan"]!=spec or spec["seed"]!=seed or result["order"]!=list(h.KEYS)
            or result["test"]!="sealed" or spec["state"]!=sha(folder/"state.pt")
            or spec["ground"]!=sha(folder/"ground.npz") or start["trace_sha"]!=spec["ground"]
            or start["sensor_sha"]!=sha(folder/"ground.sensor.pt")
            or result["fork_sha"]!=sha(folder/"fork.npz")):
        raise ValueError("Evidence changed")
    state = load(folder/"state.pt")
    first = load(folder/"ground.sensor.pt")
    with np.load(folder/"fork.npz") as z:
        view = {k:z[k] for k in z.files}
    with np.load(folder/"ground.npz") as z:
        if int(z["seed"])!=h.DEV or not np.array_equal(z["steps"],first["steps"].numpy()):
            raise ValueError("Ground inputs differ")
        ids,ages = h.eligibility(start["first"],z["steps"])
        coords = geometry(z,state)
        if (not np.array_equal(np.repeat(ids,4),view["source"])
                or not np.array_equal(np.repeat(ages[ids],4),view["branch_frame"])
                or not np.array_equal(ids,state["source"].numpy())
                or not np.array_equal(ages[ids],state["age"].numpy())):
            raise ValueError("Skipped or extra source")
        for k in ("qpos","applied_action_50hz","height_m","box_pose_50hz","wrist_end_N","chassis_hit_50hz",
                  "armor_impulse_Ns","dropped","tipped","error_m","ctrl"):
            x = z[k] if k!="ctrl" else state[k].numpy()
            for i,(j,t) in enumerate(zip(view["source"],view["branch_frame"],strict=True)):
                if not np.array_equal(view[k][:t,i],x[:t,j]):
                    raise ValueError("Prefix changed")
        if (not view["done"].any(0).all() or not np.array_equal(
              view["steps"],view["done"].argmax(0)+1) or np.any(view["steps"]<=view["branch_frame"])):
            raise ValueError("Termination changed")
        repeated = view["applied_action_50hz"][view["branch_frame"],np.arange(len(ids)*4)]
        expected = z["applied_action_50hz"][ages[ids],ids]
        delta = float(np.abs(repeated.reshape(len(ids),4,14)[:,:2]-expected[:,None]).max())
        if delta!=result["restored_error"] or delta>1.e-6:
            raise ValueError("Wrong initial command")
        full = {k:z[k] for k in z.files if k in view and k!="source"}
    full["ctrl"] = state["ctrl"].numpy()
    docs = []
    for i,tag in enumerate(("original",*h.KEYS)):
        data = full.copy()
        if i:
            for k in ("qpos","ctrl","applied_action_50hz","box_pose_50hz","error_m","height_m",
                      "armor_impulse_Ns","chassis_hit_50hz","wrist_end_N","dropped","tipped"):
                data[k] = full[k].copy()
                data[k][:,ids] = view[k][:,i-1::4]
            data["steps"] = full["steps"].copy()
            data["steps"][ids] = view["steps"][i-1::4]
        rows = h.evaluation._score(data,data["task"],"box")
        if (rows!=read(folder/(tag+"-cases.json"))
                or result["arms"][tag]!=h.support.measure(data,rows,start["first"])):
            raise ValueError("Incorrect episode metrics")
        docs.append(dict(**data,rows=rows))
    for key in h.KEYS[2:]:
        if h.paired(docs,full,view,np.asarray(result["arm_q"]),key)!=result["effects"][key]:
            raise ValueError("Effect not supported")
    return dict(seed=seed,triggered=len(ids),max_position_error_m=coords,command_error=delta,
           ground_sha=spec["ground"],fork_sha=result["fork_sha"],source=sha(folder/"result.json"))


def run(root,job):
    path = root/job
    doc = read(path/"result.json")
    end = read(root/(job+"-end.json"))
    dest = root/(job+"-recheck.json")
    if (dest.exists() or end["stage"]!="finished" or doc["test"]!="sealed"
            or doc["plan"]["dev"]!=h.DEV or doc["plan"]["keys"]!=list(h.KEYS)):
        raise ValueError("Unregistered, unfinished or repeated check")
    results = {}
    for seed,report in doc["results"].items():
        verified = validate(path/seed,int(seed))
        item = read(path/seed/"result.json")
        if (verified["source"]!=report["sha"] or report["sources"]!=verified["triggered"]
                or report["totals"]!={k:v["counts"]["all"] for k,v in item["arms"].items()}
                or report["effects"]!=item["effects"]):
            raise ValueError("Totals changed")
        results[seed] = verified
        print(seed,verified["triggered"],verified["max_position_error_m"],verified["command_error"],flush=True)
    save(dest,dict(test="sealed",version=h.VERSION,role="recheck",results=results,
                   summary_sha=sha(path/"result.json"),code=sha(Path(__file__))))


if __name__=="__main__":
    torch.set_num_threads(2)
    run(Path(sys.argv[1]),sys.argv[2])
