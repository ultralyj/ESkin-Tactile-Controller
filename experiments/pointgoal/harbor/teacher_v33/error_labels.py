"""3.3.10-L2. Verify two-stream distance labels without adding new scenes."""
from pathlib import Path
import sys

import numpy as np
import torch

from harbor.pointgoal.core import sha
from . import fast_gate, fit_more
from .evidence import read, save
from .learn import load, save as weights

VERSION = "3.3.10-L2"
NAME = "distance_labels"
PAIRS = (("bound00",431303), ("bound01",432303), ("more01",4535101),
         ("more02",4535201), ("more03",4535301), ("resume04",4535401))


def distances(initial, error, steps):
    if (initial.shape != steps.shape or error.shape[1:] != steps.shape or np.any(steps < 1)
            or np.any(steps > len(error)) or steps.ndim!=1):
        raise ValueError("Incomplete episode or scoring shift")
    minimum = np.minimum(initial, np.where(np.arange(len(error))[:,None]<steps,error,np.inf).min(0))
    if not np.isfinite(minimum).all() or (minimum<0).any():
        raise ValueError("Invalid distance")
    return minimum


def measure(folder):
    data = read(folder/"screen.json")
    episodes = read(folder/"screen-0.json")
    with np.load(folder/"screen-0.npz") as z:
        src, age = z["source"], z["branch_frame"]
        raw = distances(z["initial_error_m"],z["error_m"],z["steps"])
    if len(data)*6!=len(raw) or len(episodes)!=len(raw):
        raise ValueError("Missing original or repeated trajectories")
    for i,r in enumerate(episodes):
        if (i!=r["case"] or r["source"]!=src[i] or r["age"]!=age[i]
                or abs(r["min_error_m"]-float(raw[i]))>1e-7 or r["success"]!=(float(raw[i])<.02)):
            raise ValueError("Mismatch between outcome and original trajectory")
    found = {}
    used = set()
    for row in data:
        old, new = [], []
        if (row["source"] in found or len(row["trials"])!=2
                or {r["draw"] for r in row["trials"]}!={0,1}):
            raise ValueError("Duplicate source or sampling stream")
        for t in row["trials"]:
            k = t["lane"]
            excluded = (folder.name=="bound00" and row["source"]==355)
            if (k in used or not 0<=k<len(raw) or k%3!=2 or t["file"]!="screen-0.npz"
                    or t["action"]!=(0 if excluded else 2) or bool(t["presented"])==excluded
                    or (excluded and t["actual"]) or any(i!=row["source"] for i in src[k-2:k+1])):
                raise ValueError("Incomplete paired controls")
            f,r,y = episodes[k-2:k+1]
            if (f["success"]!=t["base_hit"] or f["clean_carry"]!=t["reference"]
                    or r["clean_carry"]!=t["control"] or y["success"]!=t["hit"]
                    or y["clean_carry"]!=t["outcome"] or f["changed"] or r["changed"]):
                raise ValueError("Wrong counterfactual role")
            used.add(k)
            old.extend(raw[k-2:k])
            new.append(raw[k])
        found[row["source"]] = [float(min(old)),float(max(new))]
    return found


def transform(x):
    if x.ndim!=2 or x.shape[1]!=2 or not torch.isfinite(x).all() or (x<0).any():
        raise ValueError("Need two finite distances per source")
    return torch.log((x/.02).clamp_min(1.)).clamp_max(3.)/3.


def compute(root):
    source, registered = fast_gate.authorized(root)
    info = source["info"]
    if (read(root/"fit06-end.json")["result"]!="expanded_fit_selected"
            or read(root/"check06-end.json")["result"]!="policy_gate_failed"
            or len(info["sources"])!=341 or [v for _,v in PAIRS]!=info["pools"]
            or info["positive"]!=143 or info["test"]!="sealed"):
        raise ValueError("Unexpected selector baseline")
    earlier = read(root/"fit06"/"fit.json")
    if (earlier["info"]!=info or earlier["selected"]!="base"
            or earlier["identity"]!=fit_more.identity() or earlier["training_sha"]!=registered["training_sha"]):
        raise ValueError("Training cohort or implementation changed")
    by_key = {}
    digests = {}
    for folder, seed in PAIRS:
        values = measure(root/folder)
        by_key.update({(seed,src):p for src,p in values.items()})
        digests[folder]={name:sha(root/folder/name) for name in ("screen.json","screen-0.json","screen-0.npz")}
    keys = [tuple(v) for v in info["sources"]]
    if (set(by_key)-set(keys)!={(431303,355)} or set(keys)-set(by_key)
            or len(keys)!=len(set(keys)) or len(keys)!=len(source["y"])):
        raise ValueError("Unregistered training row")
    dist = torch.tensor([by_key[k] for k in keys],dtype=torch.float32)
    y = transform(dist)
    positive = source["y"][:,1].bool()
    if (dist[positive,0]<.02).any() or (dist[positive,1]>=.02).any():
        raise ValueError("Robust label disagrees with the paired error")
    summary = dict(version=VERSION,n=len(keys),keys=info["sources"],gate=registered,
         hashes=digests,method=sha(Path(__file__)),version_fit06=sha(root/"fit06"/"fit.json"),
         test="sealed",role="training_only",excluded=[[431303,355]],
         original_p50_m=float(dist[:,0].median()),intervention_p50_m=float(dist[:,1].median()),
         closer_both=int((dist[:,1]<dist[:,0]).sum()),n_positive=int(positive.sum()))
    return source,dist,y,summary


def register(root):
    folder = root/NAME
    if folder.exists() or (root/"fit10.lock").exists():
        raise ValueError("Training must not precede verification")
    _,dist,y,spec = compute(root)
    folder.mkdir()
    path = folder/"distance.pt"
    weights(path,dict(minimum_m=dist,label=y))
    save(folder/"verified.json",dict(**spec,sha=sha(path)))
    print({k:v for k,v in spec.items() if k not in ("hashes","keys","gate")})


def verified(root):
    source,dist,y,doc = compute(root)
    folder = root/NAME
    path = folder/"distance.pt"
    cache = load(path)
    if (read(folder/"verified.json")!=dict(**doc,sha=sha(path))
            or not torch.equal(y,cache["label"]) or not torch.equal(dist,cache["minimum_m"])):
        raise ValueError("Unverified distance labels")
    return source,torch.cat((source["y"],y),1),sha(folder/"verified.json")


if __name__ == "__main__":
    torch.set_num_threads(2)
    register(Path(sys.argv[1]))
