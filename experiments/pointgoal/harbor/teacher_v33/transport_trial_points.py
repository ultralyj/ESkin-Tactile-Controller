"""3.3.12-P9. Independent ground trials of observation-only transport after P6."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

from harbor.pointgoal import core
from harbor.pointgoal.student import validate_inputs
from . import point_phase as p6, student_support as support, transport_fit_points as fit
from .capacity import reserve
from .evidence import read,save
from .learn import load, save as weights
from .night import Run


JOB = "bc10"
LIMITS = (.04,.05)
HEIGHT = .05
FILES = list(dict.fromkeys(p6.FILES+fit.FILES+["student_support.py","transport_trial_points.py"]))


def live_switch(age,seen,allow,entered,above):
    """Only enter at the announced instant. Leave on the first loss and never resume."""
    return (seen & allow & above & ((age==fit.gate.AGE)|((age>fit.gate.AGE)&entered)))


def velocity(previous,requested,mask,limits):
    desired = torch.where(mask[:,None],requested,0.)
    return previous + (desired-previous).clamp(-limits,limits)


class Transfer(p6.Phase):
    def __init__(self,policy,*args):
        super().__init__(*args)
        self.policy = policy
        self.register_buffer("enabled",torch.zeros_like(self.nearby))
        self.register_buffer("running",torch.zeros_like(self.nearby))
        self.register_buffer("speed_limit",self.home.new_tensor(LIMITS))
        self.record = []

    def forward(self,obs):
        validate_inputs(obs)
        previous = obs["proprio"][:,-14:]
        original = self.baseline(obs)
        cloud = obs["cloud"]
        x = p6.pm.measure(cloud)
        self.first,self.nearby,self.at_stop,age,active = p6.schedule(
            self.t,self.first,self.nearby,x,self.at_stop)
        arrived = self.first>=0
        height = cloud[:,:,:,2].amin(2)+.25
        self.enabled = self.enabled | ((age==0)&arrived&(height[:,1]>HEIGHT))
        standby,grip = self.target(x,age)
        use = active & self.enabled
        posture = torch.where(use[:,None],grip,standby)
        q = p6.toward(posture,previous[:,:12],self.home,self.limits,self.rates)
        arms = torch.where((arrived&self.enabled&~active)[:,None],previous[:,:12],q)
        standing = self.policy is None
        self.running = live_switch(age,arrived,self.enabled,self.running,(height>HEIGHT).all(1)) & (not standing)
        wish = torch.zeros_like(original[:,12:])
        if not standing:
            wish = self.policy(fit.inputs(cloud))
        after = velocity(previous[:,12:],wish,self.running,self.speed_limit)
        wheels = torch.where(arrived[:,None],0.,original[:,12:])
        wheels = torch.where((arrived & (age>=fit.gate.AGE))[:,None],after,wheels)
        action = torch.cat((arms,wheels),1)
        issued = p6.bc.limit_student_action(action.clamp(-1,1),cloud)
        self.audit.append(torch.cat((x,action,issued),1))
        self.record.append(torch.cat((height,self.enabled[:,None],self.running[:,None],wish,
                                      previous[:,12:]),1))
        self.t += 1
        return action


def confirm(actor,trace,kind):
    item = p6.confirm(actor,trace)
    observations = torch.stack(actor.record).cpu()
    values = load(trace.with_suffix(".sensor.pt"))
    steps,first = values["steps"],values["first"]
    t = torch.arange(len(observations))[:,None]
    live = t<steps
    age = t-first
    arrived = (first>=0)&(age>=0)
    permit = (first>=0)&(observations[first.clamp_min(0),torch.arange(len(first)),1]>HEIGHT)
    eligible = arrived&permit
    height = observations[:,:,:2]
    can_drive = (age>=fit.gate.AGE)&eligible
    lost = (can_drive&~(height>HEIGHT).all(2)).long().cumsum(0)>0
    drive = can_drive&~lost&(kind!="park")
    if (not torch.equal(eligible[live],observations[:,:,2].bool()[live])
            or not torch.equal(drive[live],observations[:,:,3].bool()[live])
            or not torch.isfinite(observations).all()):
        raise ValueError("Ground target or one-shot eligibility differs from observation replay")
    with np.load(trace) as z:
        u = torch.from_numpy(z["applied_action_50hz"])
    prior = torch.cat((torch.zeros_like(u[:1]),u[:-1]))
    if not torch.equal(prior[:,:,12:][live],observations[:,:,6:][live]):
        raise ValueError("Incorrect previous command")
    held = eligible&(age>=p6.pm.HORIZON)&live
    if not torch.equal(prior[:,:,:12][held],u[:,:,:12][held]):
        raise ValueError("Arms changed during transport")
    proposed = observations[:,:,4:6]
    speed = velocity(prior[:,:,12:].flatten(0,1),proposed.flatten(0,1),drive.flatten(),torch.tensor(LIMITS))
    speed = speed.reshape(*proposed.shape)
    request = values["requested"][:,:,12:]
    if (not torch.allclose(request[live&can_drive],speed[live&can_drive],atol=1e-6,rtol=0.)
            or (request[live&arrived&~can_drive].abs()>1.e-6).any()):
        raise ValueError("Invalid movement or pre-transport command")
    moving = (u[:,:,12:].abs()>1.e-5).any(2)&live&arrived
    if (moving & ~can_drive).any():
        raise ValueError("Unexpected movement")
    record = trace.with_suffix(".motion.pt")
    weights(record,observations)
    return dict(**item,grip=permit.nonzero().flatten().tolist(),motion=core.sha(record),
                moving=moving.any(0).nonzero().flatten().tolist(),engaged=(live&drive).any(0).nonzero().flatten().tolist(),
                intervened_frames=int(moving.sum()))

def progress(trace,summary):
    """Use the same horizontal projection as the primary scorer, stopping at first event."""
    ticks = summary["ticks"]
    first_bad = ticks["bad"]
    on = ticks["support"]
    with np.load(trace) as z:
        n = z["steps"]
        pose = z["box_pose_50hz"][:,:,:2]
        direction = z["goal"][:,:2]-z["start"][:,:2]
        rows = []
        for j,task in enumerate(z["task"]):
            if task!="Air":
                continue
            start = on[j]
            last = n[j]-1
            stop = first_bad[j]-1 if first_bad[j]>=0 else last
            dot = direction[j]@direction[j]
            if dot<=0.:
                raise ValueError("Invalid Air target")
            def fraction(at):
                if start<0 or at<=start:
                    return 0.
                return float((pose[at,j]-pose[start,j])@direction[j]/dot)
            rows.append(dict(case=j,first=start,bad=first_bad[j],end=int(last),
                             projected=fraction(last),prior=fraction(stop)))
    if len(rows)!=32:
        raise ValueError("Missing air cases")
    return dict(rows=rows,half=[r["case"] for r in rows if r["projected"]>=.5],
             before=[r["case"] for r in rows if r["prior"]>=.5])


def authorize(root):
    source = root/fit.JOB
    end = read(root/(fit.JOB+"-end.json"))
    outcome = read(source/"result.json")
    spec = fit.prepare(root)
    pools = list(spec["data"])
    if (end["result"]!="transport_models_ready" or outcome["plan"]!=spec
            or spec!=read(source/"protocol.json") or outcome["test"]!="sealed"
            or set(outcome["manifest"])!=set(pools) or end["student_updates"]!=outcome["student_updates"]
            or end["student_updates"]!=fit.STEPS*(2*len(pools)+len(outcome["admitted"]))
            or outcome["ppo_updates"] or outcome["supervised_updates"]!=outcome["student_updates"]):
        raise ValueError("Missing independent transport validation")
    for name,facts in outcome["manifest"].items():
        if facts["sha"]!=core.sha(source/(name+".pt")):
            raise ValueError("Changed training features")
    accepted = []
    for recipe in fit.RECIPES:
        ok = []
        for k in pools:
            key = recipe+"-"+k
            r = outcome["folds"][key]
            stats = r["validation"]
            if (r["held"]!=k or r["recipe"]!=recipe or r["updates"]!=fit.STEPS
                    or r["sha"]!=core.sha(source/(key+".pt"))
                    or stats["n"]!=outcome["manifest"][k]["frames"]
                    or stats["passed"]!=fit.passes(stats["mae"],stats["park"],stats["blind"])):
                raise ValueError("Unregistered fold")
            ok.append(stats["passed"])
        if all(ok):
            accepted.append(recipe)
    if not accepted or accepted!=outcome["admitted"] or set(accepted)!=set(outcome["full"]):
        raise ValueError("Invalid transport weights")
    return outcome


def restore(root,recipe,report,device):
    if recipe=="park":
        return None
    item = report["full"][recipe]
    file = root/fit.JOB/(recipe+"-all.pt")
    if core.sha(file)!=item["sha"] or item["updates"]!=fit.STEPS or item["held"] is not None:
        raise ValueError("Wrong final checkpoint")
    obj = load(file)
    if (obj["version"]!=fit.VERSION or obj["recipe"]!=recipe or obj["held"] is not None
            or obj["gate"]!=report["plan"]["gate"]):
        raise ValueError("Unverified full fit")
    policy = fit.Policy()
    policy.load_state_dict(obj["model"],strict=True)
    return policy.to(device).eval()

def study(run):
    root = run.root
    run.status(stage="verify_transport_student")
    learned = authorize(root)
    if (read(root/(p6.JOB+"-end.json"))["result"]!="recorded_phase_diagnostic"
            or read(root/p6.JOB/"result.json")["new_tips"]):
        raise ValueError("Require the original no-tip grasp study")
    with patch.object(p6,"DEV",fit.DEV):
        prior,tables,p5,p3,p2 = p6.prepare(root)
    methods = ["park"]+learned["admitted"]
    plan = dict(version=fit.VERSION,dev=fit.DEV,phase=prior,role="development_diagnostic",
                methods=methods,rate_limit=list(LIMITS),age=fit.gate.AGE,test="sealed",
                teacher_motion=core.sha(root/fit.JOB/"result.json"),
                code={k:core.sha(Path(__file__).with_name(k)) for k in FILES if k.endswith(".py")})
    path = root/run.name
    path.mkdir()
    run.archive(FILES)
    save(path/"protocol.json",plan)
    with reserve():
        env,alg = core.build("student",96,p6.bc.SEEDS[0],train=False)
    raw = alg.get_policy()
    rates = env.p.rates[0].clone()
    if (not torch.equal(rates.cpu(),torch.tensor(prior["rates"]))
            or not torch.equal(env.ready.cpu(),torch.tensor(prior["home"]))
            or not torch.equal(env.p.limits.cpu(),torch.tensor(prior["limits"]))):
        raise ValueError("Changed actuator calibration")
    report = dict(plan=plan,test="sealed",supervised_updates=0,student_updates=0,ppo_updates=0,
            ground={},contact={},timing={},support={},progress={},paired={},new_tips={})
    reference = None
    for seed in p6.bc.SEEDS:
        body = p6.drive.bind(raw,root/p6.pf.BASE,f"{seed}-geometry",p3["plan"],p3["fit"],p2,rates)
        for name in methods:
            run.check()
            key = f"{seed}-{name}"
            run.status(stage="transport_ground",current=key,lanes=96)
            driver = p6.pf.steering(root/p6.BASE/f"{seed}-face.pt",body,p5["plan"],p5["fit"],96,rates.device)
            policy = restore(root,name,learned,rates.device)
            actor = Transfer(policy,driver,tables,"conditioned",96,env.ready,env.p.limits,rates).eval()
            with patch.object(p6.bc,"DEV",fit.DEV):
                rows = p6.bc.ground(run,actor,env,path,key,reference)
            trace = path/(key+".npz")
            reference = reference or trace
            timing = confirm(actor,trace,name)
            with np.load(trace) as z:
                continuous = support.measure(z,rows,timing["first"])
            report["ground"][key] = p6.bc.summarize(rows)
            report["contact"][key] = p6.lift.contacts(trace,rows)
            report["timing"][key] = timing
            report["support"][key] = continuous
            report["progress"][key] = progress(trace,continuous)
            if name=="park":
                baseline = rows
            else:
                item = p6.lift.compare(baseline,rows)
                report["paired"][key] = item
                if item["new_events"]["tipped"]:
                    report["new_tips"][key] = item["new_events"]["tipped"]
            for tag in ("ground","contact","paired","timing","progress","support"):
                save(path/(tag+".json"),report[tag])
            save(path/"result.json",report)
            del actor,driver,policy
            if report["new_tips"]:
                return "transport_new_tip"
    return "student_transport_diagnostic"


if __name__=="__main__":
    torch.set_num_threads(2)
    Run(sys.argv[1],JOB,2000).execute(study)
