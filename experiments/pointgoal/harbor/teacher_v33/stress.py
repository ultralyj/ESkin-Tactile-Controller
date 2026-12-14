"""3.3.1. Stress-test frozen proposals on distinct future surface samplings.

This is training-pool diagnosis only. F, same-action F and the proposed action
share a continuation. A later independent action gate is still required.
"""
import gc
import sys
from unittest.mock import patch

import torch

from . import panel
from .carry import Carry
from .hold import Hold
from .evidence import read,save,HAZARDS,proposals
from .night import Run


class SurfaceStreams:
    def __init__(self, replay, src, multiplicity, seed):
        device=replay.env.p.q.device
        sizes=replay.static["size"].to(device)[src]
        self.values=panel.clouds(sizes,seed)
        self.lane=torch.arange(len(src),device=device).repeat_interleave(multiplicity)
        self.src=src.repeat_interleave(multiplicity)

    def __getitem__(self, key):
        frame,src=key
        if len(src)!=len(self.src):
            raise ValueError("Mismatched continuation rows")
        return self.values[frame,self.lane]


def tally(records):
    return dict(n=len(records),
                gain=sum(r["Y"]["clean_carry"] and not r["F"]["success"] and bool(r["Y"]["changed"])
                         for r in records),
                loss=sum(r["F"]["clean_carry"] and not r["Y"]["clean_carry"] for r in records),
                added=sum(any(r["Y"][k] and not r["F"][k] for k in HAZARDS) for r in records),
                sham=sum(r["F"]["clean_carry"]!=r["repeat"]["clean_carry"] for r in records),
                stable=sum(r["F"]["clean_carry"] for r in records))


def packs(candidates, repeats=8):
    """Reuse F and its control replay across all proposals for one source."""
    per_source={}
    for p in candidates:
        per_source.setdefault(p["index"],[]).append(p)
    batch,used=[],0
    for group in sorted(per_source.values(),key=lambda g:g[0]["age"]):
        cost=(len(group)+2)*repeats
        if cost>512:
            raise ValueError("Oversized group")
        if used+cost>512:
            yield batch
            batch,used=[],0
        batch.append(group)
        used+=cost
    if batch:
        yield batch


@torch.inference_mode()
def stress(run, pool, branch, seed):
    root=run.root
    src=root/pool
    dest=root/run.name
    dest.mkdir()
    run.archive(["night.py","stress.py","carry.py","hold.py","panel.py","policy.py","evidence.py",
                 "study.py","capacity.py"])
    extra=branch!="short"
    folder=root/branch if extra else src
    if extra:
        design=read(folder/"design.json")
        if design["pool"]!=pool:
            raise ValueError("Incorrect replay pool")
        controller={"3.3.1":Carry,"3.3.2":Hold}[design["version"]]
    else:
        controller=panel.Control32
    blocked=set(read(folder/("summary.json" if extra else "search.json"))["blocked"])
    rows=read(folder/"pairs.json")
    candidates=[dict(index=r["index"],source=r["source"],age=r["age"],action=a)
                for r in rows if r["stage"]!="late" for a in proposals(r["actions"],blocked)]
    repeats=8
    if not candidates:
        return "no_proposals"
    save(dest/"spec-stress.json",dict(candidates=candidates,draws=repeats,pool=pool,
                                     branch=branch,seed=seed,test="sealed"))
    all_rows=[]
    groups=list(packs(candidates,repeats))
    for start,group in enumerate(groups):
        run.status(stage="robustness",option=branch,proposals=len(candidates),
                   scenarios=len({p["source"] for p in candidates}),pack=start,packs=len(groups))
        expanded=[g for g in group for _ in range(repeats)]
        indices=[g[0]["index"] for g in expanded for _ in range(2+len(g))]
        replay=panel.Replay(src,len(indices))
        device=replay.env.p.q.device
        scene=torch.tensor([g[0]["source"] for g in expanded],device=device)
        replay.noise=None
        width=torch.tensor([len(g)+2 for g in expanded],device=device)
        streams=SurfaceStreams(replay,scene,width,seed+start)
        replay.noise=streams
        plan=torch.tensor([act for g in expanded for act in [0,0]+[r["action"] for r in g]],device=device)
        if not torch.equal(streams.src,scene.new_tensor([replay.rows[i]["source"] for i in indices])):
            raise ValueError("Incorrect future surface mapping")
        def choose(c,obs,t):
            return plan if t==0 else None
        with patch.object(panel,"Control32",controller):
            scores,_=replay.play(indices,choose,dest/f"sample-{start}",run.check)
        offset=0
        for i,g in enumerate(expanded):
            f,base=scores[offset:offset+2]
            for j,p in enumerate(g):
                y=scores[offset+2+j]
                if f["changed"] or base["changed"] or any(r["source"]!=p["source"] or
                        r["age"]!=p["age"] for r in (f,base,y)):
                    raise ValueError("Unpaired stress trial")
                all_rows.append(dict(**p,stream=i%repeats,pack=start,F=f,repeat=base,Y=y))
            offset+=len(g)+2
        del replay,streams
        gc.collect()
        torch.cuda.empty_cache()
    by_option=[dict(**p,**tally([r for r in all_rows if r["index"]==p["index"] and r["action"]==p["action"]]))
               for p in candidates]
    if any(row["n"]!=repeats for row in by_option):
        raise ValueError("Incomplete continuation coverage")
    save(dest/"trials.json",all_rows)
    save(dest/"summary.json",dict(totals=tally(all_rows),by_option=by_option))
    return "diagnosed"


if __name__=="__main__":
    root,name,pool,branch,seed=sys.argv[1:]
    Run(root,name,2200).execute(stress,pool,branch,int(seed))
