"""3.3.7-D1. Diagnostic of a single brief load-transfer allowance, training scenes only."""
import gc
import sys

import numpy as np
import torch

from . import brake, load_shift as shift, panel
from .bounded_gate import authorized
from .capacity import reserve
from .evidence import read, save, HAZARDS
from .night import Run
from .stress import SurfaceStreams
from .turn import Window
from .turn_check import score_decisions


ARMS=("F","Frepeat","R1","R1repeat","shift")
SOURCES={"batch00":("bound00",771050),"additional01":("bound01",773050)}


def select(root,pool,verified):
    name,_=SOURCES[pool]
    rows=read(root/name/"screen.json")
    out=[]
    with np.load(root/name/"screen-0.npz") as z:
        armor=z["armor_impulse_Ns"]
    valid={(r["source"],r["index"]) for r in verified if r["pool"]==pool}
    for row in rows:
        if (row["source"],row["index"]) not in valid:
            raise ValueError("Unknown training scene")
        both=[]
        for t in row["trials"]:
            if not t["brake"]:
                continue
            if t["file"]!="screen-0.npz":
                raise ValueError("Unknown source layout")
            start=t["brake"]["first"]
            arms=armor[start-5:start,t["lane"]]
            both.append(bool(((arms[:,:2,0]+arms[:,2:4,0])>2e-5).all()))
        if both==[True,True]:
            out.append(dict(source=row["source"],index=row["index"],age=row["age"]))
    return out


def repeated(row):
    return all(t["win"] for t in row["trials"])


def inspect(file,log,weight_dt,arm_idx,scores,proofs,choices,reps,rows):
    with np.load(file) as z:
        starts,ends,arms,prior,q,who,ctrl = (z[k] for k in ("branch_frame","steps","armor_impulse_Ns",
                               "prior_load","qpos","source","ctrl"))
    out=[]
    width=len(ARMS)
    for i,row in enumerate(rows):
        trials=[]
        for j in range(reps):
            idx=i*reps+j
            f=idx*width
            y=f+width-1
            if (choices[idx][:2]!=[0,0] or any(t["changed"] for t in scores[f:f+2])
                    or not (who[f:y+1]==row["source"]).all()
                    or not (starts[f:y+1]==row["age"]).all()):
                raise ValueError("Mismatched start")
            a,n=starts[y],ends[y]
            observed=log[:n-a,y]
            if not np.isfinite(observed).all() or (log[:,f:y,4:7]>.5).any():
                raise ValueError("Invalid transfer channels or modified control")
            begin=np.flatnonzero(observed[:,4]>.5)
            changes=np.flatnonzero(observed[:,5]>.5)
            if len(begin)>1 or len(changes)>shift.LIMIT or bool(len(begin))!=bool(len(changes)):
                raise ValueError("Repeated or excessive transfer")
            effect=move=0.
            t=None
            if len(begin):
                step=int(begin[0])
                t=int(a+step)
                if (step<4 or t<5 or prior[t-4:t+1,y].any() or not (observed[step-4:step+1,3]>.5).all()
                        or changes[0]!=step or changes[-1]>=step+shift.LIMIT or not choices[idx][-1]):
                    raise ValueError("Premature or unverified allowance")
                frames=arms[t-5:t,y]
                load=(frames[:,:2]+frames[:,2:4])/weight_dt[y]
                np.testing.assert_allclose(load[...,0].min(1),observed[step-4:step+1,0],rtol=2e-5,atol=1e-6)
                np.testing.assert_allclose(load[...,1].sum(1),observed[step-4:step+1,1],rtol=2e-5,atol=1e-6)
                if not ((load[...,0].min(1)>shift.MIN_NORMAL).all()
                    and (load[...,1].sum(1)>=shift.MIN_LOAD).all()
                    and (load[...,1].sum(1)<=shift.MAX_LOAD).all()
                    and (observed[step-4:step+1,2]>=shift.MIN_HEIGHT).all()):
                    raise ValueError("Insufficient load for transfer")
                effect=float(observed[step,7])
                move=float(np.abs(q[t:min(t+10,n),y][:,arm_idx]-q[t-1,y,arm_idx]).max())
            forced=np.flatnonzero(observed[:,6]>.5)
            if len(forced) and (not proofs[y] or proofs[y]["first"]!=a+forced[0]):
                raise ValueError("Failed to park immediately after the allowance")
            action=scores[y]
            comparison=scores[f:y]
            old=comparison[2:]
            added=[k for k in HAZARDS if action[k] and not all(r[k] for r in comparison)]
            lost=any((r["success"] and not action["success"]) or (r["clean_carry"]
                     and not action["clean_carry"]) for r in comparison)
            actual=bool(t is not None and effect>1e-5 and move>1e-5)
            win=bool(actual and not any(r["success"] for r in comparison) and action["clean_carry"]
                     and not added and not proofs[y] and choices[idx][2:]==[2,2,2])
            trials.append(dict(draw=j,lane=y,begin=t,changes=len(changes),command_effect=effect,
                   joint_motion=move,actual=actual,win=win,lost=lost,added=added,brake=proofs[y],
                   clean=[r["clean_carry"] for r in scores[f:y+1]],
                   base_disagreement=any(a["success"]!=b["success"] or a["clean_carry"]!=b["clean_carry"]
                                       for a,b in (comparison[:2],old))))
        out.append(dict(**row,trials=trials))
    return out

@torch.inference_mode()
def run_trials(run,folder,pool,rows,reps,stream):
    if not rows:
        return []
    n=len(rows)*reps*len(ARMS)
    if n>panel.N:
        raise ValueError("Too many paired sources")
    run.status(stage="load_transfer_test",pool=pool,lanes=n,cases=len(rows),stream=stream)
    with reserve():
        replay=panel.Replay(run.root/pool,n)
    ids=replay.env.ids
    indices=np.repeat([r["index"] for r in rows],reps*len(ARMS))
    src=ids.new_tensor([r["source"] for r in rows]).repeat_interleave(reps)
    replay.noise=None
    replay.noise=SurfaceStreams(replay,src,len(ARMS),stream)
    slots=ids%len(ARMS)
    log=torch.zeros((panel.H,n,len(shift.CHANNELS)),device=ids.device)
    weight=torch.zeros(n,device=ids.device)
    window=Window(ids)
    def decide(x):
        return torch.where((slots>=2)&brake.permitted(x),2,0)
    def choose(c,obs,t):
        if t==0:
            c.test=slots==4
            c.trial=log
            p=c.env.p
            weight.copy_(p.fields["body_mass"][:,p.box]*abs(p.host.opt.gravity[2])*.02)
        c.local_step=t
        return window.act(c,obs,decide)
    with shift.controller():
        scores,_=replay.play(indices,choose,folder/"replay",run.check)
    if replay.env.p.history_t.any() or not torch.isfinite(log).all() or (weight<=0).any():
        raise ValueError("Invalid physical response")
    choices=score_decisions(folder/"replay",window,n,len(ARMS))
    path=folder/"replay.npz"
    proofs=brake.proof(path)
    log=log.cpu().numpy()
    weight=weight.cpu().numpy()
    np.savez(folder/"load.npz",channels=np.asarray(shift.CHANNELS),measurements=log,weight_dt=weight)
    selected=inspect(path,log,weight,replay.env.p.arm_q,scores,proofs,choices,reps,rows)
    save(folder/"paired.json",selected)
    return selected


def risk(rows):
    return [r["source"] for r in rows if any(t["begin"] is not None and "tipped" in t["added"]
                                            for t in r["trials"])]


def test(run):
    valid=authorized(run.root,"gate04")
    dest=run.root/run.name
    dest.mkdir()
    run.archive(shift.FILES+["shift_trial.py","bounded_gate.py","bounded_study.py"])
    plan={pool:select(run.root,pool,valid) for pool in SOURCES}
    if sum(map(len,plan.values()))!=14:
        raise ValueError("Expected the 14 preregistered training sources")
    save(dest/"plan.json",dict(version=shift.VERSION,sources=plan,streams=SOURCES,arms=ARMS,
              split="training_diagnostic",test="sealed",n=14,max_ticks=shift.LIMIT))
    result=dict(version=shift.VERSION,screen={},stress={},passed=False,supervised_updates=0,ppo_updates=0,
                test="sealed",tips=[],eligible=[],robust=[])
    for tag,reps,offset in (("screen",2,0),("stress",8,100)):
        for pool,(_,stream) in SOURCES.items():
            rows=plan[pool] if tag=="screen" else [r for r in plan[pool]
                                          if [pool,r["source"]] in result["eligible"]]
            folder=dest/(tag+"-"+pool)
            folder.mkdir()
            data=run_trials(run,folder,pool,rows,reps,stream+offset)
            result[tag][pool]=data
            result["tips"]+=[[pool,k] for k in risk(data)]
            for r in data:
                if tag=="screen" and repeated(r):
                    result["eligible"].append([pool,r["source"]])
                if tag=="stress" and (sum(t["win"] for t in r["trials"])>=6 and
                        not any(t["lost"] or t["added"] or t["base_disagreement"] for t in r["trials"])):
                    result["robust"].append([pool,r["source"]])
            save(dest/"result.json",result)
            gc.collect()
            torch.cuda.empty_cache()
            if result["tips"]:
                return "rejected_new_tip"
        if tag=="screen" and len(result["eligible"])<3:
            return "insufficient_repeated_gain"
    result["passed"]=len(result["robust"])>=3
    save(dest/"result.json",result)
    return "supports_wider_action_check" if result["passed"] else "insufficient_robust_gain"


if __name__=="__main__":
    root,job=sys.argv[1:]
    Run(root,job,2100).execute(test)
