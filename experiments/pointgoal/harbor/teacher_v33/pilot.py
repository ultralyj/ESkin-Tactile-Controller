"""3.3.1. Pre-training paired check of causal options on the same first support states."""
from pathlib import Path
import sys
import time
from unittest.mock import patch
import torch
import numpy as np

from . import panel
from .carry import Carry, NAMES
from .night import Run
from .evidence import read, save
from .diagnose import actions
from harbor.pointgoal.core import sha


def initial_rows(folder, group):
    # Sampling by scene ID only. No outcome-dependent choice of action or branch clock.
    rows=read(folder/"states.json")
    order=[r["index"] for r in rows if r["stage"] in ("loaded","stable")]
    order=sorted(order,key=lambda i:rows[i]["source"])
    if len({rows[i]["source"] for i in order})!=len(order):
        raise ValueError("Duplicate first support")
    if group is None:
        return order
    if group=="rest":
        return order[85:]
    return order[group*85:(group+1)*85]


def validate_servo(path, arm_ids, width=6):
    """Check actual simulated first movement within the live intervention window."""
    with np.load(path) as d:
        ctrl,q,age,steps,audit,src,response=[d[k] for k in ("ctrl","qpos","branch_frame","steps","audit","source","delta")]
    out=[]
    for i in range(len(steps)):
        f = i-i%width
        if src[i]!=src[f] or age[i]!=age[f]:
            raise ValueError("Mismatched pair")
        end = min(steps[i],steps[f])
        changed = np.flatnonzero((audit[age[i]:end,i,14]>1e-6) & (response[age[i]:end,i]>1e-5))
        if not len(changed):
            out.append(None)
            continue
        begin=int(changed[0]+age[i])
        z=slice(begin,min(begin+12,end))
        dc=float(np.abs((ctrl[z,i,2:]-ctrl[z,f,2:])).max())
        dq=float(np.abs((q[z,i][:,arm_ids]-q[z,f][:,arm_ids])).max())
        out.append(dict(begin=begin,servo_rad=dc,joint_rad=dq,shadow_rad=float(response[begin,i]),
                        ok=bool(dc>1e-5 and dq>1e-5)))
    return out


@torch.inference_mode()
def pilot(run,pool,group,version="carry"):
    control,names,number=Carry,NAMES,"3.3.1"
    restricted=version=="latch"
    if version in ("hold", "latch"):
        from .hold import Hold,NAMES as hold_names
        control,names,number=Hold,hold_names,"3.3.2"
        if restricted:
            names=hold_names[:3]
    elif version!="carry":
        raise ValueError("Unknown option set")
    root=run.root
    src=root/pool
    dest=root/run.name
    dest.mkdir()
    run.archive(["night.py","pilot.py","carry.py","hold.py","panel.py","policy.py","diagnose.py","evidence.py",
                 "study.py","capacity.py"])
    started=time.monotonic()
    indices=initial_rows(src,group)
    if not indices:
        raise ValueError("Empty panel")
    width=len(names)
    count=panel.N//width
    blocked=set(range(width,6))
    script="hold" if restricted else version
    save(dest/"design.json",dict(version=number, pool=pool, names=names,indices=indices,
         variant=version,excluded=sorted(blocked),block_size=count,
         seed=read(src/"spec.json")["seed"], control=sha(Path(__file__).with_name(script+".py")),
         horizon=1000, gradients=0, origin="first_supported", delta="same-state servo difference in rad",
         test="sealed"))
    run.status(stage="carry_options", pool=pool, n=len(indices), controller_version=number)
    replay=panel.Replay(src,panel.N)
    pairs=[]
    for start in range(0,len(indices),count):
        take=indices[start:start+count]
        ids=np.repeat(take,width)
        planned=replay.env.ids%width
        planned[len(ids):]=0
        for a in blocked:
            planned.masked_fill_(planned==a,0)
        def choose(c,obs,t):
            return planned if t==0 else None
        repeats=[]
        for rep in range(2):
            run.status(block=start,repeat=rep)
            path=dest/f"batch-{start}-{rep}"
            with patch.object(panel,"Control32",control):
                scores,_=replay.play(ids,choose,path,run.check)
            stats=validate_servo(path.with_suffix(".npz"),replay.env.p.arm_q,width)
            save(dest/f"servo-{start}-{rep}.json",stats)
            for row,stat in zip(scores,stats,strict=True):
                if stat is None or not stat["ok"]:
                    row["changed"]=0
            repeats.append(scores)
        selected=[replay.rows[k] for k in take]
        with patch.object(panel,"WIDTH",width):
            pairs.extend(panel.paired(selected,repeats,blocked))
        good=panel.targets(pairs,blocked)
        save(dest/"pairs.json",pairs)
        summary=dict(n=len(pairs), positive=good, blocked=sorted(blocked),
                     actions=actions(pairs,blocked),duration_s=time.monotonic()-started)
        save(dest/"summary.json",summary)
        run.status(positive_sources=len(good),blocked=sorted(blocked))
        if len(blocked)>=5:
            break
    return "pilot_finished"


if __name__=="__main__":
    root,name,pool,part,*option=sys.argv[1:]
    group=None if part=="all" else "rest" if part=="rest" else int(part)
    Run(root,name,4000).execute(pilot,pool,group,*option)
