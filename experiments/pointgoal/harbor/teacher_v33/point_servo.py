"""3.3.4-P3. Matched study of two servo-equivalent student objectives."""
from copy import deepcopy
from pathlib import Path
import gc
import sys
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from harbor.pointgoal import core
from harbor.pointgoal.student import new_student,validate_inputs
from . import point_probe as bc, servo_targets as targets
from .capacity import reserve
from .evidence import read,save
from .learn import load,save as save_weights
from .night import Run

RAW="requested"


class Rates(nn.Module):
    """Training output is fractions of calibrated joint travel and two base commands."""
    def __init__(self,actor):
        super().__init__()
        self.actor=actor

    def forward(self,obs):
        validate_inputs(obs)
        return self.actor.mlp(self.actor.get_latent(obs)).tanh()


class Velocity(nn.Module):
    """Decode from the previous *issued* action. No runtime access to actuator registers."""
    def __init__(self,actor,rates):
        super().__init__()
        self.network=Rates(actor)
        self.register_buffer("rates",rates.clone())

    def forward(self,obs):
        command=self.network(obs)
        actor=self.network.actor
        previous=obs["proprio"][:,-14:-2]
        start=targets.radians(previous,actor.home,actor.limits)
        ref=start+self.rates*targets.PERIOD*command[:,:12]
        arm=targets.normalize(ref,actor.home,actor.limits).clamp(-1,1)
        return torch.cat((arm,command[:,-2:]),1)


def bind(actor,path,rates):
    if path.parent.name==targets.ORIGINAL:
        actor.load_state_dict(load(path),strict=True)
        return actor.eval()
    obj=load(path)
    if (obj["version"]!=targets.VERSION or obj["recipe"] not in targets.RECIPES
            or obj["recipe"]!=path.stem.split("-")[-1] or obj["seed"] not in bc.SEEDS
            or not torch.equal(obj["rates"],rates.cpu())):
        raise ValueError("Servo checkpoint metadata changed")
    actor.load_state_dict(obj["actor"],strict=True)
    return (Velocity(actor,rates) if obj["recipe"]=="velocity" else actor).eval()


@torch.inference_mode()
def held_error(model,actor,rates,pool,raw,check):
    """One-step tracking error following teacher history, physical radians."""
    device=actor.home.device
    answer=[]
    for k,rows in enumerate(pool["rows"].split(512)):
        if not k%16:
            check()
        x,y=bc.split_batch(rows.to(device))
        if raw is not None:
            prev_start=targets.PREVIOUS
            # The original actor expects the unmodified previous arm request.
            old=raw[k*512:k*512+len(rows),prev_start:prev_start+12].to(device)
            obs={**x,"proprio":torch.cat((x["proprio"][:,:33],old,x["proprio"][:,-2:]),1)}
        else:
            obs=x
        command=bc.limit_student_action(model(obs).clamp(-1,1),obs["cloud"])
        pre=targets.radians(x["proprio"][:,-14:-2],actor.home,actor.limits)
        demand=targets.radians(command[:,:12],actor.home,actor.limits)
        expected=targets.radians(y[:,:12],actor.home,actor.limits)
        step=rates*targets.STEP
        for _ in range(targets.HOPS):
            pre=pre+(demand-pre).clamp(-step,step)
        answer.append(torch.cat(((pre-expected).abs(),(command[:,-2:]-y[:,-2:]).abs()),1).cpu())
    values=torch.cat(answer)
    if not torch.isfinite(values).all():
        raise ValueError("Nonfinite validation values")
    def metrics(v):
        return dict(rows=len(v),arm_rad_mae=float(v[:,:12].mean()),drive_mae=v[:,-2:].mean(0).tolist())
    return dict(all=metrics(values),servo=metrics(values[pool["flags"]]))


def contacts(path):
    with np.load(path) as data:
        h=data["armor_impulse_Ns"]
        n=data["steps"]
        live=np.arange(len(h))[:,None]<n
        dual=((h[:,:,:2,0]+h[:,:,2:4,0])>2e-5).all(2)&live
        return dict(dual=np.flatnonzero(dual.any(0)).tolist(),
                    sustained=np.flatnonzero((dual[0:-4]&dual[1:-3]&dual[2:-2]&dual[3:-1]&dual[4:]).any(0)).tolist(),
                    max_height_m=float(np.max(data["height_m"][live])))


def run_study(run):
    root=run.root
    dest=root/run.name
    run.status(stage="physical_label_check")
    prior=read(root/targets.LEDGER/"verified.json")
    groups,plan=targets.reconstruct(root)
    if prior!=plan:
        raise ValueError("Observed labels or code have changed since verification")
    dest.mkdir()
    run.archive(targets.FILES)
    save(dest/"protocol.json",plan)
    train=groups.pop("train")
    other=groups.pop("off_source")
    data=train["rows"]
    rate_y=train["velocity"]
    reference=root/targets.ORIGINAL
    raw=load(root/other["check"]["job"]/"examples.pt").float()
    with reserve():
        env,alg=core.build("student",96,bc.SEEDS[0],train=False)
    rates=env.p.rates[0].clone()
    if (not torch.equal(rates.cpu(),torch.tensor(plan["train"]["rates"]))
            or not torch.equal(env.ready.cpu(),torch.tensor(plan["home"]))
            or not torch.equal(env.p.limits.cpu(),torch.tensor(plan["limits"]))):
        raise ValueError("Different arm calibration at evaluation")
    fitted={}
    paths={}
    completed=0
    for i,seed in enumerate(bc.SEEDS):
        if i:
            del alg,actor,net
            gc.collect()
            torch.cuda.empty_cache()
            alg=new_student(env,seed)
        actor=alg.get_policy()
        initial=deepcopy(actor.state_dict())
        paths[f"{seed}-{RAW}"]=reference/f"{seed}-augmented.pt"
        for recipe in targets.RECIPES:
            key=f"{seed}-{recipe}"
            run.status(stage="student_servo_bc",current=key,completed=completed)
            actor.load_state_dict(initial,strict=True)
            torch.manual_seed(seed)
            if recipe=="velocity":
                dataset=data.clone()
                dataset[:,-14:-2]=rate_y
                net=Rates(actor)
            else:
                dataset=data
                net=actor
            def progress(done):
                run.state.update(supervised_updates=completed+done,student_updates=completed+done)
            info=bc.fit(net,dataset,seed,run.check,progress=progress)
            completed+=bc.STEPS
            run.status(supervised_updates=completed,student_updates=completed,completed=completed)
            path=dest/(key+".pt")
            save_weights(path,dict(actor=actor.state_dict(),rates=rates,version=targets.VERSION,seed=seed,recipe=recipe))
            obj=load(path)
            if any(not torch.equal(v.cpu(),obj["actor"][k]) for k,v in actor.state_dict().items()):
                raise ValueError("Invalid save or resume")
            paths[key]=path
            fitted[key]=dict(**info,sha=core.sha(path),seed=seed,recipe=recipe)
            save(dest/"fitted.json",fitted)
            del dataset
    report=dict(plan=plan,fit=fitted,offline={},ground={},contact={},paired={},
                supervised_updates=completed,ppo_updates=0,test="sealed")
    first=None
    scores={}
    for key,path in paths.items():
        run.status(stage="student_servo_review",current=key)
        legacy=key.endswith("-"+RAW)
        expected=plan["baseline"][path.name] if legacy else fitted[key]["sha"]
        if core.sha(path)!=expected:
            raise ValueError("Changed comparison checkpoint")
        model=bind(actor,path,rates)
        report["offline"][key]=held_error(model,actor,rates,other,raw if legacy else None,run.check)
        save(dest/"offline.json",report["offline"])
        with patch.object(bc,"DEV",targets.DEV):
            rows=bc.ground(run,model,env,dest,key,first)
        trace=dest/(key+".npz")
        scores[key]=rows
        first=first or trace
        report["ground"][key]=bc.summarize(rows)
        report["contact"][key]=contacts(trace)
        save(dest/"ground.json",report["ground"])
        save(dest/"contact.json",report["contact"])
    for seed in bc.SEEDS:
        for recipe in targets.RECIPES:
            key=f"{seed}-{recipe}"
            report["paired"][key]=bc.compare(scores[f"{seed}-{RAW}"],scores[key])
    save(dest/"result.json",report)
    return "recorded_servo_diagnostic"


if __name__=="__main__":
    root,job=sys.argv[1:]
    Run(root,job,3000).execute(run_study)
