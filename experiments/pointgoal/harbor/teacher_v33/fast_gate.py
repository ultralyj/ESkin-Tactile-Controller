"""3.3.6. Seal efficient training sources, then verify the unchanged action separately."""
from pathlib import Path
import sys
import time
from unittest.mock import patch

import torch

from harbor.pointgoal.core import sha
from . import brake, fast_pool as pool, turn_resume as recovery
from .bounded_rank import tensors as old_tensors
from .evidence import read, save
from .learn import load, save as save_weights
from .night import Run
from .turn import NAMES


JOB="verify06"
LEDGER="verify06-registered"
prior_checks=pool.check_earlier


def archive(root,name):
    return root/(recovery.JOB if name==recovery.PARENT else name)


def check_earlier(root,name):
    if name!=JOB:
        raise ValueError("Only the fresh verification may consume the recovered job")
    prior_checks(root,recovery.PARENT)
    inspect(root,recovery.PARENT,False)


class VerificationRun(Run):
    def archive(self,files):
        super().archive([*files,"turn_resume.py"])


def inspect(root,name,check_files):
    """Recompute the admission rule. Neither elapsed time nor repeated frames are labels."""
    role=pool.role(name)
    if role=="benchmark_only":
        raise ValueError("A repeat cannot become a new training source")
    seed,stream=pool.JOBS[name]
    folder=archive(root,name)
    protocol=read(folder/"protocol.json")
    end=read(root/(folder.name+"-end.json"))
    result=read(folder/"result.json")
    valid=role=="verification"
    if (end["stage"]!="finished" or end.get("result")!=("turn_action_verified" if valid else "turn_sources_checked")
            or protocol["job"]!=name or protocol["version"]!=pool.VERSION or protocol["role"]!=role
            or protocol["hashes"]!=pool.hashes() or protocol["test"]!="sealed"
            or protocol["split"]!=("dev" if valid else "train") or protocol["action"]!=2
            or protocol["stream"]!=stream or protocol["seed"]!=seed or protocol["n"]!=512
            or protocol["surface"]!=seed+1 or protocol["reset"]!=seed+2
            or any(result[k]!=v for k,v in protocol.items()) or result["new_tips"]
            or result["supervised_updates"] or result["ppo_updates"] or result["restore"]["command"]>1e-6
            or result["restore"]["servo"]>1e-5):
        raise ValueError("Invalid protocol, response or controller")
    evidence=result["evidence"]
    required={"ground.npz","turns.pt","state.pt","restore.json","ground.json","protocol.json",
              "screen.json","stress.json"}
    if valid:
        required.update(("confirm.json","frozen.json"))
    if name==recovery.PARENT:
        source=recovery.parent(root)
        if (result["resume"]!=source or read(folder/"resume.json")!=source
                or any(evidence.get(k)!=v for k,v in source["original"].items())
                or end["start"]<=read(root/(name+"-end.json"))["finished"]):
            raise ValueError("Unauthenticated resumption")
        required.add("resume.json")
    if valid or name==recovery.PARENT:
        required.add("alignment.json")
        alignment=read(folder/"alignment.json")
        seen=sum(r["n"] for r in alignment)
        expected=result["candidates"]+sum(result[k]["n"]*result[k]["draws"]*3
                                          for k in ("screen","stress","confirm") if k in result)
        if (not alignment or seen!=expected or alignment[0]["n"]!=result["candidates"]
                or any(r["aligned_max"]>pool.panel.TOL or r["outside_after"] for r in alignment)):
            raise ValueError("Restoration tolerance or coverage failed")
    if not required<=set(evidence):
        raise ValueError("Missing trajectory evidence")
    for key,digest in evidence.items():
        if Path(key).name!=key or (check_files or key.endswith(".json") or key=="turns.pt") and sha(folder/key)!=digest:
            raise ValueError("Changed response evidence")
    table=load(folder/"turns.pt")
    screen=read(folder/"screen.json")
    x,age,src=table["x"],table["age"],table["source"]
    base=read(folder/"ground.json")
    n=len(screen)
    if (len(base)!=512 or [r["source"] for r in base]!=list(range(512))
            or any(r["changed"] or r["requested"] for r in base)
            or x.shape!=(n,len(NAMES)) or tuple(table["names"])!=NAMES
            or not torch.isfinite(x).all() or not brake.permitted(x).all()
            or n!=len(src.unique()) or n!=result["restore"]["n"] or n!=result["candidates"]
            or any(int(source)<0 or int(source)>=512 for source in src)):
        raise ValueError("Repeated, incomplete or out-of-range source")
    def check(rows,ids,reps,first,label):
        chunk=512//(reps*3)
        if [r["index"] for r in rows]!=ids or pool.new_tips(rows):
            raise ValueError("Unsafe or incomplete selection")
        for i,r in enumerate(rows):
            j=r["index"]
            if (r["source"]!=int(src[j]) or r["age"]!=int(age[j])
                    or len(r["trials"])!=reps or not 0<r["age"]<1000):
                raise ValueError("State mismatch")
            for k,t in enumerate(r["trials"]):
                lane=(i%chunk*reps+k)*3+2
                if (t["file"]!=f"{label}-{i//chunk*chunk}.npz" or t["file"] not in evidence
                        or t["lane"]!=lane or t["stream_row"]!=lane//3 or t["draw"]!=k
                        or t["stream"]!=first+i//chunk or not t["presented"] or t["action"]!=2
                        or t["win"] and (not t["actual"] or not t["response"]["ok"] or t["base_hit"]
                        or not t["outcome"] or t["sham"] or t["lost"] or t["new_events"] or t["brake"])):
                    raise ValueError("Matched response identity or movement error")
    check(screen,list(range(n)),2,stream,"screen")
    first=pool.sources(screen,base,valid)
    stress=read(folder/"stress.json")
    check(stress,first,8,stream+100,"stress")
    if valid:
        picks=[r["index"] for r in stress if pool.confirmed(r,8)]
        frozen=read(folder/"frozen.json")
        if (frozen!=dict(indices=picks,seed=stream+200,screen=evidence["screen.json"],
                        stress=evidence["stress.json"]) or len(picks)<pool.MIN_VALID):
            raise ValueError("Verification choices changed")
        final=read(folder/"confirm.json")
        check(final,picks,2,stream+200,"confirm")
        original=pool.confirm_report(final,base,picks)
        if not original["passed"] or original!=result["confirmation"] or not result["passed"]:
            raise ValueError("Failed independent action check")
        return original
    positive=[r["index"] for r in stress if pool.good_train(r,base)]
    if result["positive"]!=positive:
        raise ValueError("Training labels disagree with repeated simulation")
    return x,base,screen,stress,positive


def label(row,base,more,positive):
    """Loss examples and F anchors retain their votes even when repeated F disagrees."""
    trials=row["trials"]
    history=trials+more
    # Training stability is tagged from a separate ground rollout and from the paired references.
    anchor=bool(base["success"] or any(t["base_hit"] or t["control"] or t["sham"] for t in history))
    harm=any(pool.risk(t) or t["original_events"] or (base["success"] and not t["hit"])
             or (base["clean_carry"] and not t["outcome"]) for t in history)
    if positive and (harm or anchor or not pool.confirmed(row,2)):
        raise ValueError("Positive has inconsistent anchor or loss evidence")
    return [0,int(positive),0,0,0,0,int(harm),0,0,0,int(anchor)]


def data(root,check_files):
    prior,y,details=old_tensors(root,"gate04")
    samples=[prior]
    targets=[y]
    keys=[[k[0],k[1]] for k in details["sources"]]
    pools=list(details["pools"])
    archives={}
    counts={}
    for name in pool.TRAIN:
        x,base,screen,stress,positive=inspect(root,name,check_files)
        seed=pool.JOBS[name][0]
        by_id={r["index"]:r["trials"] for r in stress}
        match=[r for r in screen if all(t["actual"] for t in r["trials"])]
        if not set(positive)<={r["index"] for r in match}:
            raise ValueError("Unactuated positive")
        labels=[label(r,base[r["source"]],by_id.get(r["index"],[]),r["index"] in positive) for r in match]
        keys.extend([seed,r["source"]] for r in match)
        samples.append(x[[r["index"] for r in match]])
        targets.append(torch.tensor(labels,dtype=y.dtype))
        pools.append(seed)
        counts[name]=dict(rows=len(match),positive=len(positive))
        archives[name]=sha(archive(root,name)/"result.json")
    x,y=torch.cat(samples),torch.cat(targets)
    if (len(keys)!=len({tuple(k) for k in keys}) or len(pools)!=len(set(pools))
            or pool.JOBS[JOB][0] in pools or len(x)!=len(y) or not torch.isfinite(x).all()
            or not brake.permitted(x).all() or y[len(prior):,1].sum()<pool.MIN_TRAIN):
        raise ValueError("Invalid or insufficient independent data")
    info=dict(version=pool.VERSION,pools=pools,rows=len(keys),initial_rows=len(prior),
              counts=y.sum(0).long().tolist(),positive=int(y[:,1].sum()),by_job=counts,
              allowed=details["allowed"],sources=keys,features=list(NAMES),test="sealed",
              first_labels_sha=details["labels_sha"],archives=archives)
    return dict(x=x,y=y,info=info)


def register(root):
    folder=root/LEDGER
    if (root/JOB).exists() or (root/(JOB+".lock")).exists() or folder.exists():
        raise ValueError("Need fresh verification data")
    check_earlier(root,JOB)
    table=data(root,True)
    folder.mkdir()
    save_weights(folder/"training.pt",table)
    save(folder/"training.json",table["info"])
    seed,stream=pool.JOBS[JOB]
    spec=dict(version=pool.VERSION,time=time.time(),job=JOB,seed=seed,stream=stream,
              sources=pool.hashes(),gate=sha(Path(__file__)),recovery=sha(Path(recovery.__file__)),test="sealed",
              training_sha=sha(folder/"training.pt"),index_sha=sha(folder/"training.json"))
    save(folder/"plan.json",spec)
    return spec


def authorized(root):
    folder=root/LEDGER
    plan=read(folder/"plan.json")
    seed,stream=pool.JOBS[JOB]
    if (plan["time"]>=read(root/(JOB+"-end.json"))["start"] or plan["version"]!=pool.VERSION
            or plan["sources"]!=pool.hashes() or plan["gate"]!=sha(Path(__file__))
            or plan["recovery"]!=sha(Path(recovery.__file__))
            or plan["seed"]!=seed or plan["stream"]!=stream or plan["job"]!=JOB or plan["test"]!="sealed"
            or plan["training_sha"]!=sha(folder/"training.pt") or plan["index_sha"]!=sha(folder/"training.json")):
        raise ValueError("Invalid or late preregistration")
    check_earlier(root,JOB)
    inspect(root,JOB,True)
    table=load(folder/"training.pt")
    rebuilt=data(root,True)
    if (table["info"]!=rebuilt["info"] or table["info"]!=read(folder/"training.json")
            or not torch.equal(rebuilt["x"],table["x"]) or not torch.equal(rebuilt["y"],table["y"])):
        raise ValueError("Changed training observations or labels")
    return table,plan


if __name__=="__main__":
    root=Path(sys.argv[1])
    if len(sys.argv)!=2:
        raise ValueError("Only a single distinct verification job may be created")
    register(root)
    with patch.object(pool,"check_earlier",check_earlier),recovery.alignment(root/JOB):
        VerificationRun(root,JOB,3000).execute(pool.sample,True)
