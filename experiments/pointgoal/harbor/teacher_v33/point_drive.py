"""3.3.6-P3. Does hiding previous base commands make the point controller steer?"""
from copy import deepcopy
import gc
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from torch import nn

from harbor.pointgoal import core, evaluation
from harbor.pointgoal.student import new_student, validate_inputs
from . import drive_audit, point_lift as prior, point_probe as bc, point_servo as servo
from .capacity import reserve
from .evidence import read, save
from .learn import load, save as save_weights
from .night import Run


VERSION = "3.3.6-P3"
BASE = "bc03"
DEV = 4361503
FITS = ("masked", "geometry")
CONTROLS = ("mixed", *FITS)
WIDTH = 23
FILES = prior.FILES+["point_drive.py","drive_audit.py"]


def features(cloud):
    """Axis-aligned point extents and bearing. +X left, forward -Y. SI units."""
    points = cloud[..., :3]
    high, low = points.amax(2), points.amin(2)
    mid = (high+low)*.5
    radius = mid[...,:2].norm(dim=2, keepdim=True)
    facing = torch.stack((mid[...,0],-mid[...,1]),2)/radius.clamp_min(.01)
    # Fixed scales. Center, dimensions, heading and radius of each observed cloud.
    per_set = torch.cat((mid,2*(high-low),facing,radius,4*(low[...,2:3]+.25)),2)
    return torch.cat((per_set.flatten(1),2*(mid[:,1]-mid[:,0])),1)


class Actor(nn.Module):
    """Mask both issued base commands on every call. No privileged state or task labels."""
    def __init__(self, original, recipe):
        super().__init__()
        if recipe not in FITS or original.mlp[0].in_features!=222:
            raise ValueError("Unexpected model")
        self.actor = original
        self.project = None
        if recipe=="geometry":
            self.project = nn.Linear(WIDTH,original.mlp[0].out_features,bias=False,device=original.home.device)
            nn.init.zeros_(self.project.weight)

    @property
    def home(self):
        return self.actor.home

    @property
    def limits(self):
        return self.actor.limits

    def get_latent(self,obs):
        validate_inputs(obs)
        p = obs["proprio"]
        masked = {k:obs[k] for k in bc.INPUTS}
        masked["proprio"] = torch.cat((p[:,:-2],torch.zeros_like(p[:,-2:])),1)
        latent = self.actor.get_latent(masked)
        return latent if self.project is None else torch.cat((latent,features(obs["cloud"])),1)

    def mlp(self,z):
        if self.project is None:
            return self.actor.mlp(z)
        h = self.actor.mlp[0](z[:,:-WIDTH])+self.project(z[:,-WIDTH:])
        for i, layer in enumerate(self.actor.mlp):
            if i:
                h = layer(h)
        return h


def prepare(root, check):
    source, data = prior.prepare(root,check)
    completed = read(root/(BASE+"-end.json"))
    report = read(root/BASE/"result.json")
    if (completed.get("result") != "recorded_lift_diagnostic" or completed["stage"]!="finished"
            or report["plan"]!=source or report["test"]!="sealed" or report["new_tips"]
            or report["supervised_updates"]!=4*bc.STEPS or report["ppo_updates"]
            or DEV in {source["dev"],*evaluation.SEEDS.values(),*source["seed"],source["gate"]["seed"],
                       *(r["seed"] for r in source["audits"].values())}):
        raise ValueError("Incompatible previous study")
    baseline = {}
    for seed in bc.SEEDS:
        key = f"{seed}-mixed"
        digest = core.sha(root/BASE/(key+".pt"))
        if report["fit"][key]["sha"]!=digest:
            raise ValueError("Changed mixed baseline")
        baseline[key] = digest
    plan = dict(version=VERSION,prior=core.sha(root/BASE/"result.json"),base=BASE,baseline=baseline,
                train=source,dev=DEV,test="sealed",role="diagnostic_only",recipes=list(FITS),
                controls=list(CONTROLS),width=WIDTH,reset_previous_base=True,period_s=.02,
                hashes={f:core.sha(Path(__file__).with_name(f)) for f in FILES if f.endswith(".py")})
    return plan, data, report


def bind(raw,folder,key,plan,fitted,source,rates):
    seed_text,recipe = key.split("-")
    seed = int(seed_text)
    if seed not in bc.SEEDS or recipe not in CONTROLS:
        raise ValueError("Unrecognized model")
    if recipe=="mixed":
        bounds = torch.tensor(plan["train"]["bounds"],device=rates.device)
        path = folder.parent/BASE/(key+".pt")
        if core.sha(path)!=plan["baseline"][key]:
            raise ValueError("Base mismatch")
        return prior.bind(raw,path,seed,recipe,rates,bounds,plan["train"],source["fit"])
    path = folder/(key+".pt")
    if core.sha(path)!=fitted[key]["sha"]:
        raise ValueError("Changed masked checkpoint")
    obj = load(path)
    if (obj["version"]!=VERSION or obj["seed"]!=seed or obj["recipe"]!=recipe
            or not torch.equal(obj["rates"],rates.cpu()) or obj["prior"]!=plan["prior"]):
        raise ValueError("Wrong method, calibration or source")
    actor = Actor(raw,recipe)
    actor.load_state_dict(obj["actor"],strict=True)
    return servo.Velocity(actor,rates).eval()


def mean_error(windows):
    length = sum(r["rows"] for r in windows)
    return [sum(r["rows"]*r["feedback"][i] for r in windows)/length for i in range(2)]


def passes(report, method):
    if method not in FITS:
        raise ValueError("Unknown treatment")
    for seed in bc.SEEDS:
        key = f"{seed}-{method}"
        if not report["paired"][key]["lift_passed"]:
            return False
        old = report["history"][f"{seed}-mixed"]["mae"]
        measured = report["history"][key]["mae"]
        if not all(a<b for a,b in zip(measured,old,strict=True)):
            return False
    return True


def train(run, dest, plan, data):
    with reserve():
        env, alg = core.build("student",96,bc.SEEDS[0],train=False)
    rates = env.p.rates[0].clone()
    if (not torch.equal(rates.cpu(),data[4]) or not torch.equal(env.ready.cpu(),data[2])
            or not torch.equal(env.p.limits.cpu(),data[3])):
        raise ValueError("Calibration mismatch")
    fitted = {}
    completed = 0
    for i,seed in enumerate(bc.SEEDS):
        if i:
            del alg,actor,body
            gc.collect()
            torch.cuda.empty_cache()
            alg = new_student(env,seed)
        body = alg.get_policy()
        initial = deepcopy(body.state_dict())
        for recipe in FITS:
            key = f"{seed}-{recipe}"
            run.status(stage="drive_student_bc", current=key, completed=completed)
            body.load_state_dict(initial,strict=True)
            actor = Actor(body,recipe)
            torch.manual_seed(seed)
            def progress(done):
                run.state.update(student_updates=completed+done,supervised_updates=completed+done)
            stats = prior.fit(actor,data,seed,"mixed",run.check,progress)
            completed += bc.STEPS
            run.status(student_updates=completed,supervised_updates=completed,completed=completed)
            path = dest/(key+".pt")
            save_weights(path,dict(version=VERSION,seed=seed,recipe=recipe,actor=actor.state_dict(),
                                   prior=plan["prior"],rates=rates))
            item = load(path)
            if any(not torch.equal(v.cpu(),item["actor"][k]) for k,v in actor.state_dict().items()):
                raise ValueError("Incorrect save")
            fitted[key] = dict(**stats,sha=core.sha(path),seed=seed,recipe=recipe)
            save(dest/"fitted.json",fitted)
    return env, body, rates, fitted, completed


def study(run):
    root = run.root
    dest = root/run.name
    dest.mkdir()
    run.archive(FILES)
    run.status(stage="checking_drive_training")
    plan, data, source = prepare(root,run.check)
    save(dest/"protocol.json",plan)
    run.check()
    run.status(stage="drive_setup")
    env, body, rates, fitted, updates = train(run,dest,plan,data)
    del data
    gc.collect()
    report = dict(plan=plan,fit=fitted,history={},ground={},contact={},paired={},new_tips={},
                  test="sealed",student_updates=updates,supervised_updates=updates,ppo_updates=0)
    run.status(stage="history_sensitivity")
    values,cal,meta = drive_audit.prefix(root)
    if not torch.equal(cal,rates.cpu()):
        raise ValueError("Different control period or rates")
    check_actor = drive_audit.cpu_actor()
    report["diagnostic_sample"] = meta
    for seed in bc.SEEDS:
        for method in CONTROLS:
            key = f"{seed}-{method}"
            run.check()
            model = bind(check_actor,dest,key,plan,fitted,source,cal)
            windows = drive_audit.test(model,values)
            if method!="mixed" and any(w["one_step"]!=w["feedback"] or w["zero_history"]!=w["one_step"]
                                       for w in windows):
                raise ValueError("Base command history not masked")
            report["history"][key] = dict(windows=windows,mae=mean_error(windows))
            save(dest/"history.json",report["history"])
    del check_actor, values
    reference = None
    for seed in bc.SEEDS:
        for method in CONTROLS:
            key = f"{seed}-{method}"
            run.status(stage="drive_student_ground",current=key)
            model = bind(body,dest,key,plan,fitted,source,rates)
            with patch.object(bc,"DEV",DEV):
                rows = bc.ground(run,model,env,dest,key,reference)
            trace = dest/(key+".npz")
            reference = reference or trace
            report["ground"][key] = bc.summarize(rows)
            report["contact"][key] = prior.contacts(trace,rows)
            if method=="mixed":
                baseline = rows
            else:
                change = prior.compare(baseline,rows)
                report["paired"][key] = change
                if change["new_events"]["tipped"]:
                    report["new_tips"][key] = change["new_events"]["tipped"]
            for k in ("ground","contact","paired"):
                save(dest/(k+".json"),report[k])
            if report["new_tips"]:
                save(dest/"result.json",report)
                return "drive_student_new_tip"
    report["drive_lift_pass"] = {name:passes(report,name) for name in FITS}
    report["task_pass"] = {k:all(report["paired"][f"{s}-{k}"]["passed"] for s in bc.SEEDS)
                           for k in FITS}
    save(dest/"result.json",report)
    return "recorded_drive_diagnostic"


if __name__=="__main__":
    torch.set_num_threads(2)
    root,job = sys.argv[1:]
    Run(root,job,3000).execute(study)
