"""3.3.4-P3. Physical target equivalence from recorded training rows, CPU only."""
from pathlib import Path
import sys

import numpy as np
import torch

from harbor.pointgoal.core import sha, digest
from . import point_probe as source
from .bounded_gate import authorized
from .evidence import read, save
from .learn import load


VERSION="3.3.4-P3"
LEDGER="servo_targets01"
ORIGINAL="bc01"
DEV=4361303
PERIOD=.020
STEP=.002
HOPS=10
MAX_ERROR=1e-5
RECIPES=("reference","velocity")
PROPRIO=source.WIDTHS[0]
PREVIOUS=PROPRIO+33
FILES=["servo_targets.py","point_servo.py","point_probe.py","bounded_points.py","point_demos.py",
       "point_set.py","capacity.py","night.py","PLAN.md"]


def calibration(root):
    path=root/ORIGINAL
    report=read(path/"result.json")
    plan=report["plan"]
    if (read(root/(ORIGINAL+"-end.json")).get("result")!="student_probe_recorded"
            or plan["version"]!=source.VERSION or plan["test"]!="sealed"
            or plan["point_model"]!=digest() or report["supervised_updates"]!=4*source.STEPS
            or DEV in (plan["dev"],plan["train"]["seed"],plan["off_source"]["seed"])
            or report["ppo_updates"] or plan["gate"]!="gate04"):
        raise ValueError("Unexpected prior experiment")
    reference={}
    for seed in source.SEEDS:
        file=path/f"{seed}-augmented.pt"
        data=load(file)
        if report["fit"][file.stem]["sha"]!=sha(file):
            raise ValueError("Wrong student baseline")
        if not reference:
            home,limits=data["home"],data["limits"]
        elif not (torch.equal(home,data["home"]) and torch.equal(limits,data["limits"])):
            raise ValueError("Inconsistent static calibration")
        reference[file.name]=sha(file)
    if home.shape!=(12,) or limits.shape!=(12,2) or not ((home>limits[:,0])&(home<limits[:,1])).all():
        raise ValueError("Bad arm calibration")
    return plan,reference,home,limits


def normalize(q,home,limits):
    offset=q-home
    return offset/torch.where(offset>=0,limits[:,1]-home,home-limits[:,0])


def radians(cmd,home,limits):
    return home+cmd*torch.where(cmd>=0,limits[:,1]-home,home-limits[:,0])


def verify_path(start,end,raw,capped,reference,velocity,home,limits,rates):
    """All four requests begin at the recorded pre-action servo position."""
    if (start.shape!=end.shape or raw.shape!=end.shape or (rates<=0).any()
            or any(not torch.isfinite(x).all() for x in (start,end,raw,capped,reference,velocity,rates))
            or velocity.abs().max()>1.0001 or reference.abs().max()>1.00001):
        raise ValueError("Unrealizable or nonfinite servo target")
    requests=(raw,capped,reference,normalize(start+rates*PERIOD*velocity.clamp(-1,1),home,limits))
    goals=[radians(x.clamp(-1,1),home,limits) for x in requests]
    state=[start.clone() for _ in requests]
    errors=[0.]*len(state)
    step=rates*STEP
    for _ in range(HOPS):
        for j,goal in enumerate(goals):
            state[j]+=(goal-state[j]).clamp(-step,step)
            errors[j]=max(errors[j],float((state[j]-state[0]).abs().max()))
    final=[float((u-end).abs().max()) for u in state]
    if max(errors[2:]+[final[0]]+final[2:])>MAX_ERROR:
        raise ValueError("Servos do not agree at 2 ms resolution")
    return dict(order=["requested","q_half_clipped","reference","velocity"],
                max_error_per_substep_rad=errors,max_error_to_log_rad=final)


def reencode(root,pool,rows,index,flag,home,limits):
    folder=root/pool["job"]
    rates=load(root/pool["pool"]/"bank.pt")["p.rates"]
    if rates.shape[1:]!=(12,) or not torch.equal(rates,rates[0].expand_as(rates)):
        raise ValueError("Variable rate calibration")
    rates=rates[0].clone()
    with np.load(folder/"ground.npz") as z:
        target=torch.from_numpy(z["applied_action_50hz"])
        ctrl=torch.from_numpy(z["ctrl"])[:,:,2:]
    t=torch.cat([torch.arange(r["steps"]) for r in index])
    j=torch.cat([torch.full((r["steps"],),r["source"],dtype=torch.long) for r in index])
    start=torch.where((t>0)[:,None],ctrl[t-1,j],home)
    end=ctrl[t,j]
    actual=target[t,j]
    if (len(t)!=len(rows) or not torch.equal(rows[:,-14:],actual.half())
            or not torch.equal(rows[t==0,PREVIOUS:PREVIOUS+14],torch.zeros_like(rows[t==0,PREVIOUS:PREVIOUS+14]))
            or not torch.equal(rows[t>0,PREVIOUS:PREVIOUS+14],target[t[t>0]-1,j[t>0]].half())):
        raise ValueError("Unaligned command or stale history")
    request=actual[:,:12]
    obs_q=rows[:,PROPRIO:PROPRIO+12].float()
    anchor=normalize(obs_q,home,limits)
    reachable=normalize(end,home,limits)
    velocity=(end-start)/(rates*PERIOD)
    clipped=(anchor+(request-anchor).clamp(-.5,.5)).clamp(-1,1)
    response=verify_path(start,end,request,clipped,reachable,velocity,home,limits,rates)
    # Decode through the policy's actual previous action for the second representation.
    previous=normalize(start,home,limits)
    decoded=normalize(radians(previous,home,limits)+rates*PERIOD*velocity.clamp(-1,1),home,limits)
    response["history_roundtrip_rad"]=float((radians(decoded.clamp(-1,1),home,limits)-end).abs().max())
    if response["history_roundtrip_rad"]>MAX_ERROR or (reachable-anchor).abs().max()>.5:
        raise ValueError("Invalid previous-action reconstruction")
    over=(request-anchor).abs().amax(1)>.501
    changed=rows.float()
    changed[:,PREVIOUS:PREVIOUS+12]=previous
    changed[:,-14:-2]=reachable
    if (not torch.equal(rows[:,:PREVIOUS].float(),changed[:,:PREVIOUS])
            or not torch.equal(rows[:,PREVIOUS+12:-14].float(),changed[:,PREVIOUS+12:-14])
            or not torch.equal(rows[:,-2:].float(),changed[:,-2:])):
        raise ValueError("Changed a point, a sensor or a base command")
    report=dict(job=folder.name,scenes=len(index),n=len(rows),rates=rates.tolist(),response=response,
          beyond_half=int(over.sum()),early=int((over&(t<20)).sum()),early_rows=int((t<20).sum()),
          intervention_beyond_half=int(over[flag].sum()),actual_max=float((reachable-anchor).abs().max()),
          requested_max=float((request-anchor).abs().max()),previous_max=float(previous.abs().max()))
    return changed,velocity.clamp(-1,1),report


def reconstruct(root):
    plan,old,home,limits=calibration(root)
    records=authorized(root,plan["gate"])
    groups={}
    for name,expected in (("train","batch00"),("off_source","additional01")):
        entry=plan[name]
        rows,index,flags,mask,info=source.dataset(root,entry["job"],expected,plan["gate"],records)
        if info!=entry:
            raise ValueError("Changed training or comparison records")
        data,velocity,report=reencode(root,info,rows,index,flags,home,limits)
        groups[name]=dict(rows=data,velocity=velocity,index=index,flags=flags,check=report)
    if groups["train"]["check"]["rates"]!=groups["off_source"]["check"]["rates"]:
        raise ValueError("Different arm calibrations")
    result=dict(version=VERSION,baseline=old,train=groups["train"]["check"],other=groups["off_source"]["check"],
             plan_sha=sha(root/ORIGINAL/"protocol.json"),home=home.tolist(),limits=limits.tolist(),
             sources={f:sha(Path(__file__).with_name(f)) for f in FILES if f.endswith(".py")},
             prior=ORIGINAL,development=DEV,seeds=list(source.SEEDS),examples=source.BATCH,steps=source.STEPS,
             recipes=list(RECIPES),test="sealed",role="diagnostic_only",ppo_updates=0)
    return groups,result


def prepare(root):
    folder=root/LEDGER
    if folder.exists() or (root/"bc02.lock").exists():
        raise ValueError("Student comparison must follow a fresh target check")
    _,result=reconstruct(root)
    folder.mkdir()
    save(folder/"verified.json",result)
    print(result["train"],result["other"])


if __name__=="__main__":
    root,=sys.argv[1:]
    torch.set_num_threads(2)
    prepare(Path(root))
