"""3.3.11-P6. Sensor-triggered profile versus the matched, unmodified P5 student."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from harbor.pointgoal import core,evaluation
from harbor.pointgoal.student import validate_inputs
from . import phase_profiles as pp, phase_measure as pm, point_face as pf
from . import point_drive as drive, point_lift as lift, point_probe as bc, servo_targets as targets
from .capacity import reserve
from .evidence import read, save
from .learn import load, save as save_weights
from .night import Run

DEV = 4361803
BASE = "bc06"
JOB = "bc07"
RECIPES = ("face","average","conditioned")
FILES = list(dict.fromkeys(pf.FILES+["phase_measure.py","phase_profiles.py","point_phase.py"]))


def toward(goal, previous, home, limits, rates):
    start = targets.radians(previous,home,limits)
    travel = rates*targets.PERIOD
    end = start+(goal-start).clamp(-travel,travel)
    return targets.normalize(end,home,limits).clamp(-1.,1.)


def schedule(t, first, prior_near, x, saved):
    nearby = pm.near(x) & (t>=pm.WARM)
    begin = (first<0) & nearby & prior_near
    first = torch.where(begin,t,first)
    saved = torch.where(begin[:,None],x,saved)
    age = t-first
    running = (first>=0) & (age<pm.HORIZON)
    return first,nearby,saved,age,running


def match(coef, features):
    return (coef*features[:,:,None]).sum(1)


class Phase(nn.Module):
    """One controller per non-resetting ground evaluation."""
    def __init__(self, baseline, tables, recipe, n, home, limits, rates):
        super().__init__()
        if recipe not in RECIPES:
            raise ValueError("Unregistered phase study")
        self.baseline = baseline
        self.recipe = recipe
        for name,v in dict(**tables,home=home,limits=limits,rates=rates).items():
            self.register_buffer(name,v.to(home.device))
        self.register_buffer("first",torch.full((n,),-1,dtype=torch.long,device=home.device))
        self.register_buffer("nearby",torch.zeros_like(self.first,dtype=torch.bool))
        self.register_buffer("at_stop",home.new_zeros(n,7))
        self.t = 0
        self.audit = []

    def target(self, x, age):
        prep = min(self.t,pm.WARM)
        step = age.clamp(0,pm.HORIZON-1)
        if self.recipe=="average":
            return self.average[prep][None,:],self.average[pm.WARM+1+step]
        early = pp.basis(x,True)
        late = pp.basis(self.at_stop,False)
        return match(self.prepare[prep][None,:,:],early),match(self.grasp[step],late)

    def forward(self, obs):
        validate_inputs(obs)
        if len(obs["cloud"])!=len(self.first):
            raise ValueError("Phase records cannot spill across different batches")
        original = self.baseline(obs)
        x = pm.measure(obs["cloud"])
        self.first,self.nearby,self.at_stop,age,active = schedule(
            self.t,self.first,self.nearby,x,self.at_stop)
        prev = obs["proprio"][:,-14:-2]
        if self.recipe=="face":
            action = original
        else:
            standby,grasp = self.target(x,age)
            q = torch.where(active[:,None],grasp,standby)
            arms = toward(q,prev,self.home,self.limits,self.rates)
            use = (self.first<0) | active
            arms = torch.where(use[:,None],arms,original[:,:12])
            wheels = torch.where(active[:,None],0.,original[:,-2:])
            action = torch.cat((arms,wheels),1)
        issued = bc.limit_student_action(action.clamp(-1,1),obs["cloud"])
        self.audit.append(torch.cat((x,action,issued),1))
        self.t += 1
        return action


def confirm(actor,path):
    extra = torch.stack(actor.audit).cpu()
    sensed,requested,issued = extra[:,:,:7],extra[:,:,7:21],extra[:,:,21:]
    with np.load(path) as z:
        steps = torch.from_numpy(z["steps"]).long()
        actual = torch.from_numpy(z["applied_action_50hz"])
    if (len(steps)!=96 or actual.shape!=issued.shape or not torch.isfinite(extra).all()
            or steps.min()<1 or steps.max()>len(issued)):
        raise ValueError("Missing issued commands or nonfinite observations")
    t = torch.arange(len(issued))[:,None]
    live = t<steps[None,:]
    if not torch.equal(actual[live],issued[live]):
        raise ValueError("Recorded commands do not match the protected requests")
    first = torch.tensor([pm.trigger(sensed[:int(n),j]) for j,n in enumerate(steps)])
    logged = actor.first.cpu()
    if not torch.equal(first,torch.where(logged<steps,logged,-1)):
        raise ValueError("Timing differs from sensor-only replay")
    active = (first[None,:]>=0) & (t>=first[None,:]) & (t<first[None,:]+pm.HORIZON) & live
    start = torch.cat((torch.zeros_like(issued[:1,:,:12]),issued[:-1,:,:12]),0)
    home,limits = actor.home.cpu(),actor.limits.cpu()
    q = targets.radians(issued[:,:,:12],home,limits)
    prev = targets.radians(start,home,limits)
    limit = actor.rates.cpu()*targets.PERIOD
    excess = float(((q-prev).abs()-limit)[live].max())
    if actor.recipe!="face" and (requested[:,:,12:][active].any() or excess>1e-5):
        raise ValueError("Unexpected wheel command or joint speed")
    file = path.with_suffix(".sensor.pt")
    save_weights(file,dict(sensors=sensed,requested=requested,steps=steps,first=first))
    if not torch.equal(load(file)["sensors"],sensed):
        raise ValueError("Timing table could not be read back")
    return dict(first=first.tolist(), n=int((first>=0).sum()),
                active=0 if actor.recipe=="face" else int(active.sum()),
                command_excess_rad=excess, sensor_sha=core.sha(file), trace_sha=core.sha(path))


def prepare(root):
    p5 = read(root/BASE/"result.json")
    p3 = read(root/pf.BASE/"result.json")
    p2 = read(root/drive.BASE/"result.json")
    plan = p5["plan"]
    if (read(root/(BASE+"-end.json")).get("result")!="recorded_face_diagnostic"
            or p5["test"]!="sealed" or p5["new_tips"] or p5["student_updates"]!=4*pf.STEPS
            or p5["ppo_updates"] or plan["prior"]!=core.sha(root/pf.BASE/"result.json")
            or p3["plan"]["prior"]!=core.sha(root/drive.BASE/"result.json")
            or p3["plan"]["train"]["point_model"]!=core.digest()
            or any(core.sha(Path(__file__).with_name(k))!=v for k,v in plan["hashes"].items())
            or DEV in evaluation.SEEDS.values() or DEV in [v[0] for v in pm.fm.fast_pool.JOBS.values()]
            or any(read(u).get("dev")==DEV for u in root.glob("bc*/protocol.json"))):
        raise ValueError("Unverified baseline or repeated comparison")
    tables,verified = pp.validate(root)
    measured = read(root/pm.CACHE/"verified.json")
    if (measured["gate"]!=p3["plan"]["train"]["gate"]
            or DEV in [r["seed"] for r in measured["jobs"].values()]
            or DEV==measured["gate"]["seed"]):
        raise ValueError("Inconsistent training sources")
    meta = dict(version=pm.VERSION,dev=DEV,role="diagnostic_only",test="sealed",recipes=list(RECIPES),
          prior=core.sha(root/BASE/"result.json"),profiles=verified,inputs=pm.LIMITS,horizon=pm.HORIZON,
          home=p3["plan"]["train"]["home"],limits=p3["plan"]["train"]["limits"],
          rates=p3["plan"]["train"]["rates"],seeds=list(bc.SEEDS),
          hashes={k:core.sha(Path(__file__).with_name(k)) for k in FILES if k.endswith(".py")})
    return meta,tables,p5,p3,p2


def study(run):
    root = run.root
    dest = root/run.name
    dest.mkdir()
    run.archive(FILES)
    run.status(stage="confirm_phase_profiles")
    plan,tables,p5,p3,p2 = prepare(root)
    save(dest/"protocol.json",plan)
    with reserve():
        env,alg = core.build("student",96,bc.SEEDS[0],train=False)
    raw = alg.get_policy()
    rates = env.p.rates[0].clone()
    if (not torch.equal(rates.cpu(),torch.tensor(plan["rates"]))
            or not torch.equal(env.ready.cpu(),torch.tensor(plan["home"]))
            or not torch.equal(env.p.limits.cpu(),torch.tensor(plan["limits"]))):
        raise ValueError("Changed controller calibration")
    report = dict(plan=plan,ground={},contact={},entry={},timing={},paired={},vs_average={},new_tips={},
                  supervised_updates=0,student_updates=0,ppo_updates=0,test="sealed")
    reference = None
    for seed in bc.SEEDS:
        body = drive.bind(raw,root/pf.BASE,f"{seed}-geometry",p3["plan"],p3["fit"],p2,rates)
        for recipe in RECIPES:
            run.check()
            key = f"{seed}-{recipe}"
            run.status(stage="phase_ground",current=key)
            base = pf.steering(root/BASE/f"{seed}-face.pt",body,p5["plan"],p5["fit"],96,rates.device)
            actor = Phase(base,tables,recipe,96,env.ready,env.p.limits,rates).eval()
            with patch.object(bc,"DEV",DEV):
                rows = bc.ground(run,actor,env,dest,key,reference)
            trace = dest/(key+".npz")
            reference = reference or trace
            report["ground"][key] = bc.summarize(rows)
            report["contact"][key] = lift.contacts(trace,rows)
            report["timing"][key] = confirm(actor,trace)
            with np.load(trace) as z:
                entry = pf.entry_audit.evaluate(z)
            report["entry"][key] = {k:int((v>=0).sum()) for k,v in entry.items()}
            if recipe=="face":
                baseline = rows
            else:
                item = lift.compare(baseline,rows)
                report["paired"][key] = item
                if item["new_events"]["tipped"]:
                    report["new_tips"][key] = item["new_events"]["tipped"]
                if recipe=="average":
                    control = rows
                else:
                    item = lift.compare(control,rows)
                    report["vs_average"][key] = item
                    if item["new_events"]["tipped"]:
                        report["new_tips"][key+"_vs_average"] = item["new_events"]["tipped"]
            for field in ("ground","contact","paired","timing","entry","vs_average"):
                save(dest/(field+".json"),report[field])
            del actor,base
            if report["new_tips"]:
                save(dest/"result.json",report)
                return "phase_new_tip"
    for label,metric in (("lift_pass","lift_passed"),("task_pass","passed")):
        report[label] = all(report[g][f"{s}-conditioned"][metric] for g in ("paired","vs_average")
                            for s in bc.SEEDS)
    save(dest/"result.json",report)
    return "recorded_phase_diagnostic"


if __name__=="__main__":
    torch.set_num_threads(2)
    root, = sys.argv[1:]
    Run(root,JOB,2400).execute(study)
