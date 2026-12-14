"""3.3.6-P1. Recheck all candidate prefixes independently of downstream outcomes."""
from pathlib import Path
import sys

import numpy as np
import torch

from harbor.pointgoal.core import sha
from . import fast_pool as pool, lift_prefix as lift, servo_targets as physical
from .evidence import read,save
from .learn import load

CHECKS="lift-audits"
TRACES=("done","armor_impulse_Ns","height_m","wrist_end_N","chassis_hit_50hz",
        "tipped","dropped","ctrl","applied_action_50hz","steps")


def verify(root,job,home,limits,emit=False):
    role=pool.role(job)
    if role not in ("train","benchmark_only") or (emit and role!="train"):
        raise ValueError("Unseen and repeated scenes cannot train a controller")
    path=root/job
    spec=read(path/"protocol.json")
    if (spec["role"]!=role or spec["job"]!=job or spec["split"]!="train"
            or spec["seed"]!=pool.JOBS[job][0] or spec["hashes"]!=pool.hashes()):
        raise ValueError("Wrong training source")
    meta=read(path/"lift.json")
    if (meta["seed"]!=spec["seed"] or meta["role"]!=role or meta["version"]!=lift.VERSION
            or meta["stage"]!="lift_only" or meta["frequency"]!=50 or meta["limit"]!=lift.STEPS
            or meta["stable_steps"]!=lift.STABLE or meta["inputs"]!={k:list(v) for k,v in lift.INPUTS.items()}
            or meta["test"]!="sealed" or meta["sha"]!=sha(path/"lift.pt")):
        raise ValueError("Incorrect stage, input schema or file digest")
    state=load(path/"state.pt")
    rates=state["snapshot"]["p.rates"]
    if not torch.equal(rates,rates[0].expand_as(rates)):
        raise ValueError("Unexpected rate calibration")
    rates=rates[0]
    with np.load(path/"ground.npz") as replay:
        if (not np.array_equal(replay["source"],np.arange(512)) or replay["branch_frame"].any()
                or not (replay["task"]=="Air").all()):
            raise ValueError("A suffix was substituted for the ground pass")
        z={k:replay[k] for k in TRACES}
    entries=lift.qualified(z)
    if not z["done"].any(0).all() or not np.array_equal(z["steps"],z["done"].argmax(0)+1):
        raise ValueError("Incorrect source duration")
    n=sum(length for j,length in entries)
    values=load(path/"lift.pt")
    corrections=torch.empty((n,24),dtype=torch.float32) if emit else None
    can_shift=torch.zeros(n,dtype=torch.bool) if emit else None
    if (values.shape!=(n,lift.WIDTH) or values.dtype!=torch.float16 or meta["scenes"]!=len(entries)
            or n!=meta["frames"] or len(entries)!=len(meta["index"])):
        raise ValueError("Missing raw lift examples")
    offset=0
    maximum=0.
    # All observations remain FP16 on the host. Verify servo paths in FP32.
    over=0
    min_target=torch.zeros(12)
    max_target=torch.zeros(12)
    valid_contact=0
    for a in range(0,len(entries),16):
        block=entries[a:a+16]
        tt=[]
        jj=[]
        end=offset
        for idx,(j,count) in enumerate(block,a):
            if meta["index"][idx]!=dict(source=j,length=count,offset=end) or count>z["steps"][j]:
                raise ValueError("Duplicate, unqualified or reordered source")
            tt.append(np.arange(count))
            jj.append(np.full(count,j))
            end+=count
        j,t=np.concatenate(jj),np.concatenate(tt)
        obs=values[offset:end]
        if not torch.isfinite(obs).all():
            raise ValueError("Nonfinite student input")
        previous=obs[:,physical.PREVIOUS:physical.PREVIOUS+14]
        action=torch.from_numpy(z["applied_action_50hz"][t,j])
        if (previous[t==0].any() or not torch.equal(obs[:,-14:],action.half())
                or not torch.equal(previous[t>0],torch.from_numpy(z["applied_action_50hz"][t[t>0]-1,j[t>0]]).half())):
            raise ValueError("Incorrectly shifted observation")
        start=torch.from_numpy(z["ctrl"][t-1,j,2:])
        start[t==0]=home
        stop=torch.from_numpy(z["ctrl"][t,j,2:])
        q=obs[:,physical.PROPRIO:physical.PROPRIO+12].float()
        anchor=physical.normalize(q,home,limits)
        ref=physical.normalize(stop,home,limits)
        raw=action[:,:12]
        clip=(anchor+(raw-anchor).clamp(-.5,.5)).clamp(-1,1)
        velocity=(stop-start)/(rates*physical.PERIOD)
        check=physical.verify_path(start,stop,raw,clip,ref,velocity,home,limits,rates)
        maximum=max(maximum,*check["max_error_per_substep_rad"][2:],*check["max_error_to_log_rad"][2:])
        prior_goal=physical.normalize(start,home,limits)
        decoded=physical.radians(prior_goal,home,limits)+velocity.clamp(-1,1)*rates*physical.PERIOD
        maximum=max(maximum,float((decoded-stop).abs().max()))
        if maximum>physical.MAX_ERROR:
            raise ValueError("Velocity reference mismatch after reconstruction")
        over+=int(((raw-anchor).abs()>.501).any(1).sum())
        min_target=torch.minimum(min_target,ref.amin(0))
        max_target=torch.maximum(max_target,ref.amax(0))
        impulse=z["armor_impulse_Ns"][t,j]
        valid_contact+=int(((impulse[:,:2,0]+impulse[:,2:4,0])>2e-5).all(1).sum())
        if emit:
            corrections[offset:end,:12]=prior_goal
            corrections[offset:end,12:]=velocity.clamp(-1,1)
            # Augment only the uncontacted part of an approach and never perturb
            # the reset action. Metadata are for sampling and do not enter the actor.
            free=(impulse[:,:4,0]<=2e-5).all(1)
            for col,length in block:
                choose=j==col
                active=np.logical_and.accumulate(free[choose])
                free[choose]=active
            can_shift[offset:end]=torch.from_numpy(free&(t>0))
        offset=end
    audit=dict(version=lift.VERSION,job=job,role=role,seed=spec["seed"],frames=n,
               sources=[s for s,c in entries],episodes=len(entries),max_servo_error_rad=maximum,dual=valid_contact,
               rates=rates.tolist(),unreachable=over,minimum=min_target.tolist(),maximum=max_target.tolist(),
               hashes={k:sha(path/k) for k in ("ground.npz","state.pt","lift.json","lift.pt")},
               checker=sha(Path(__file__)),test="sealed")
    return audit,(values,corrections,can_shift) if emit else None


def check(root,job):
    dest=root/CHECKS
    dest.mkdir(exist_ok=True)
    path=dest/(job+".json")
    if path.exists():
        raise ValueError("Already verified")
    _,_,home,limits=physical.calibration(root)
    audit,_=verify(root,job,home,limits)
    save(path,audit)
    print({k:audit[k] for k in ("job","role","episodes","frames","max_servo_error_rad","dual","unreachable")})


if __name__=="__main__":
    root,job=sys.argv[1:]
    torch.set_num_threads(2)
    check(Path(root),job)
