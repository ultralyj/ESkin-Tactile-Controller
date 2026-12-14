"""CPU reconstruction of matched teacher results from independent full replays."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

from harbor.pointgoal import core, evaluation
from . import brake, bounded_rank, fork_air, more_check, panel
from .evidence import arm_indices, physical, read, save


BASIC=("steps","initial_error_m","initial_pose","error_m","box_pose_50hz","height_m",
    "goal","rotation","start","armor_impulse_Ns","wrist_end_N","chassis_hit_50hz","dropped","tipped")
EXTRA=("source","branch_frame","applied_action_50hz","qpos","ctrl","delta","done")
MARKS=("success","clean_carry","dropped","wrist","chassis","tipped")


def verify_replay(folder,name,source,age):
    with np.load(folder/(name+".npz")) as f:
        values={k:f[k] for k in BASIC+EXTRA}
        ends=values["done"]
        if (not np.array_equal(source,values["source"]) or not np.array_equal(age,values["branch_frame"])
                or not ends.any(0).all() or not np.array_equal(1+ends.argmax(0),values["steps"])
                or not np.all(f["task"]=="Air")):
            raise ValueError("Changed source order or terminal time")
        scores=evaluation._score(values,f["task"],"box")
    original=read(folder/(name+".json"))
    for i,(a,b) in enumerate(zip(scores,original,strict=True)):
        if b["source"]!=source[i] or b["age"]!=age[i] or any(b[k]!=v for k,v in a.items()):
            raise ValueError("Reconstructed scores differ")
    return {k:values[k] for k in EXTRA+("steps",)},original


def compare(a,b):
    """a and b are matched by source, including unselected ground trajectories."""
    if len(a)!=len(b) or any(r["source"]!=s["source"] for r,s in zip(a,b,strict=True)):
        raise ValueError("Inconsistent comparison")
    return {k:dict(first_only=[r["source"] for r,s in zip(a,b) if r[k] and not s[k]],
              second_only=[s["source"] for r,s in zip(a,b) if s[k] and not r[k]]) for k in MARKS}

def verify(root,job,nets,digest,arm_q,expanded=False):
    folder=root/job
    doc=read(folder/"result.json")
    spec=doc["spec"]
    names=more_check.KEYS if expanded else fork_air.KEYS
    select=more_check.compare if expanded else fork_air.decide
    seeds=more_check.SOURCES if expanded else fork_air.SOURCES
    if (spec["dev_seed"]!=seeds[job] or spec["weights"]!=digest or spec["test"]!="sealed"
            or spec["protocol"]!=core.sha(Path(fork_air.__file__)) or spec["split"]!="dev"
            or spec["arms"]!=list(names) or spec["n"]!=512 or spec!=read(folder/"spec.json")
            or doc["snapshot_sha"]!=core.sha(folder/"state.pt")
            or doc["choices_sha"]!=core.sha(folder/"choices.json")):
        raise ValueError("Changed model, raw state or protocol")
    ts=core.load(folder/"turns.pt")
    states=core.load(folder/"state.pt")
    selected=select(ts["x"],nets)
    src=ts["source"].numpy()
    age=ts["age"].numpy()
    if (not torch.equal(selected,ts["choices"]) or not torch.equal(ts["age"],states["age"])
            or not torch.equal(ts["source"],states["source"]) or states["spec"]!=spec):
        raise ValueError("Decision differs from score-free inputs")
    tags=read(folder/"choices.json")
    with patch.object(fork_air,"KEYS",names):
        if tags!=fork_air.manifest(src.tolist(),age.tolist(),selected):
            raise ValueError("Changed choice table")
    prefix,base=verify_replay(folder,"ground",np.arange(512),np.zeros(512,int))
    cols=np.repeat(src,3)
    starts=np.repeat(age,3)
    replay,trial=verify_replay(folder,"matched",cols,starts)
    for i,(j,t) in enumerate(zip(cols,starts,strict=True)):
        if t<1 or t>=prefix["steps"][j] or t>=replay["steps"][i]:
            raise ValueError("No live matched start")
        for k in ("qpos","ctrl","applied_action_50hz"):
            if not np.array_equal(prefix[k][:t,j],replay[k][:t,i]):
                raise ValueError("Changed prefix")
    command=np.abs(prefix["applied_action_50hz"][age,src,None]-replay[
        "applied_action_50hz"][starts, np.arange(len(cols))].reshape(-1,3,14)[:,:2]).max()
    if not np.isfinite(command) or command>panel.TOL or float(command)!=doc["command_max"]:
        raise ValueError("F command restoration failed")

    proof=brake.proof(folder/"matched.npz")
    evidence=[]
    for j in range(len(tags)):
        f,y=3*j,3*j+2
        if proof[f] or proof[f+1]:
            raise ValueError("Unwanted stop in reference")
        response=physical(replay["ctrl"],replay["qpos"],starts,replay["steps"],cols,
                          f,y,arm_q,replay["delta"])
        evidence.append(fork_air.result(base[src[j]],*trial[f:f+3],response,proof[y]))
    if evidence!=read(folder/"evidence.json"):
        raise ValueError("Different physical evidence")
    with patch.object(fork_air,"KEYS",names):
        per_arm={k:fork_air.summarize(base,trial[2::3],tags,evidence,k) for k in ("F",*names)}
    if per_arm!=doc["arms"]:
        raise ValueError("Changed comparison arms")
    cases={}
    for name in ("F",*names):
        scores=list(base)
        if name!="F":
            for i,row in enumerate(tags):
                if row["selected"][name]:
                    scores[row["source"]]=trial[i*3+2]
        cases[name]=scores
    pairs={}
    for a in names[2:]:
        compare_against=["opposite"]
        if expanded and not a.startswith("old"):
            compare_against.append("old"+a[-1])
        for b in compare_against:
            different=[r["source"] for r in tags if r["selected"][a]!=r["selected"][b]]
            pairs[a+"-"+b]=dict(decision_disagreement=different,metrics=compare(cases[a],cases[b]))
    hashes={name:core.sha(folder/name) for name in ("ground.npz","matched.npz","result.json","turns.pt",
               "ground.json","matched.json","evidence.json","choices.json","state.pt")}
    return dict(job=job,source_sha=hashes,seed=spec["dev_seed"],n=spec["n"],opportunities=doc["opportunities"],
                selected=len(tags),command_max=float(command),pairs=pairs,arms=per_arm)


def aggregate(items):
    if (not items or len(items)!=len({a["seed"] for a in items})
            or any(set(z["arms"])!=set(items[0]["arms"]) for z in items)):
        raise ValueError("Repeated seed or inconsistent controls")
    arms={}
    keys=(*MARKS,"selected","actual","gain","direct_gain","original_loss","any_hit_loss","any_clean_loss",
          "disagreement","net","any_new_events","brake","clean_change")
    for arm in items[0]["arms"]:
        def get(k):
            all_scores=(a["arms"][arm][k] for a in items)
            return sum(len(r) if isinstance(r,list) else r for r in all_scores)
        arms[arm]={key:get(key) for key in keys}
    pairs={}
    for tag in items[0]["pairs"]:
        p=[a["pairs"][tag] for a in items]
        pairs[tag]=dict(disagreement=sum(len(a["decision_disagreement"]) for a in p),
            counts={key:[sum(len(a["metrics"][key][kind]) for a in p)
                         for kind in ("first_only","second_only")] for key in MARKS})
    return dict(n=sum(a["n"] for a in items),seeds=[a["seed"] for a in items],
                total_turns=sum(a["opportunities"] for a in items),arms=arms,pairs=pairs)


@torch.inference_mode()
def run(root,tag,jobs):
    expanded=tag=="compare06"
    if tag not in ("compare04","compare06") or len(jobs)<1:
        raise ValueError("Unknown model set or empty panel")
    prescribed=more_check.SOURCES if expanded else fork_air.SOURCES
    if jobs!=list(prescribed)[:len(jobs)]:
        raise ValueError("No skipping pending or negative panels")
    path=root/(tag+"-"+str(len(jobs))+".json")
    if path.exists():
        raise ValueError("Report already exists")
    if expanded:
        selected=read(root/"fit06"/"fit.json")["selected"]
        nets,fit=more_check.comparison_models(root/"fit06"/selected,"cpu")
    else:
        nets,fit=bounded_rank.models(root/"fit04","cpu")
    weights=[v["sha"] for v in fit["results"].values()]
    joints=arm_indices()
    records=[verify(root,job,nets,weights,joints,expanded) for job in jobs]
    report=aggregate(records)
    save(path,dict(version="3.3.8",code_sha=core.sha(Path(__file__)),weights=weights,
              role="matched_development_replay_audit",test="sealed",records=records,summary=report))
    print(path,report["n"],{k:(v["clean_carry"],v["gain"],v["any_hit_loss"],v["any_new_events"])
                              for k,v in report["arms"].items()})


if __name__=="__main__":
    root,tag,*jobs=sys.argv[1:]
    torch.set_num_threads(2)
    run(Path(root),tag,jobs)
