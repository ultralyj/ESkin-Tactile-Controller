"""3.3.6-P5. Sensor-only steering fit, arms and subsequent carry controller frozen."""
from pathlib import Path
from unittest.mock import patch
import sys

import numpy as np
import torch
from torch import nn

from harbor.pointgoal import core, evaluation
from harbor.pointgoal.student import validate_inputs
from . import entry_audit, face_measure as fm, point_drive as drive
from . import point_probe as bc, point_lift as lift
from .capacity import reserve
from .evidence import read, save
from .learn import load, save as save_weights
from .night import Run

BASE = "bc04"
DEV = 4361703
RECIPES = ("center", "face")
STEPS = 4096
BATCH = 512
FILES = list(dict.fromkeys(drive.FILES+["point_face.py", "face_measure.py", "entry_audit.py", "night_ledger.py"]))


def observation(x, recipe):
    if recipe == "center":
        return torch.cat((x[:,:fm.BASE],torch.zeros_like(x[:,fm.BASE:])),1)
    if recipe == "face":
        return x
    raise ValueError("Unknown steering input")


def network():
    return nn.Sequential(nn.Linear(fm.WIDTH,128), nn.SiLU(), nn.Linear(128,128),
                         nn.SiLU(), nn.Linear(128,128), nn.SiLU(), nn.Linear(128,2), nn.Tanh())


class Steering(nn.Module):
    """One instance per ground evaluation, without automatic reset."""
    def __init__(self, student, head, recipe, n, device):
        super().__init__()
        self.student = student
        self.head = head
        self.recipe = recipe
        self.register_buffer("high", torch.zeros(n,dtype=torch.long,device=device))
        self.register_buffer("first", torch.full((n,),-1,dtype=torch.long,device=device))
        self.steps = 0

    def forward(self, obs):
        validate_inputs(obs)
        if len(obs["cloud"]) != len(self.high):
            raise ValueError("Use a fresh controller for a separate evaluation")
        base = self.student(obs)
        x, floor, _, _ = fm.inputs(obs["cloud"])
        self.high = torch.where(floor > fm.FLOOR, self.high+1, 0)
        self.first = torch.where((self.first<0) & (self.high>=3), self.steps, self.first)
        self.steps += 1
        command = self.head(observation(x, self.recipe))
        wheels = torch.where(self.first[:,None]<0, command, base[:,12:])
        return torch.cat((base[:,:12], wheels), 1)


def prepare(root, check):
    original = read(root/BASE/"result.json")
    p = original["plan"]
    file = root/fm.CACHE/"verified.json"
    audit = read(file)
    if (read(root/(BASE+"-end.json")).get("result") != "recorded_drive_diagnostic"
            or original["new_tips"] or original["test"]!="sealed" or original["ppo_updates"]
            or original["student_updates"] != 4*bc.STEPS or p["version"]!=drive.VERSION
            or p["train"]["point_model"]!=core.digest() or p["test"]!="sealed"
            or not audit["passed"] or audit["test"]!="sealed" or audit["version"]!=fm.VERSION
            or audit["features"]!=fm.WIDTH or audit["stride"]!=fm.STRIDE or audit["latch_ticks"]!=3
            or audit["floor_m"]!=fm.FLOOR or audit["code"]!=fm.code()
            or set(audit["sources"])!=set(fm.SOURCES) or len(fm.SOURCES)!=4
            or any(v!=core.sha(Path(__file__).with_name(k)) for k,v in p["hashes"].items())):
        raise ValueError("Unverified point geometry or changed steering baseline")
    check()
    _, registered = fm.fast_gate.authorized(root)
    if (registered != audit["guard"] or registered!=p["train"]["gate"]
            or DEV in {p["dev"],p["train"]["dev"],registered["seed"],*evaluation.SEEDS.values(),
                       *(k["seed"] for k in audit["sources"].values())}
            or any(read(u).get("dev")==DEV for u in root.glob("bc*/protocol.json"))):
        raise ValueError("Inconsistent training source or previously used scene")
    rows = []
    for name in fm.SOURCES:
        check()
        _, verified = fm.identity(root,name)
        spec = audit["sources"][name]
        f = file.parent/(name+".pt")
        x = load(f)
        if (verified != p["train"]["audits"][name] or spec["sources"]!=verified["sources"]
                or spec["table"]!=core.sha(root/fm.prefix_audit.CHECKS/(name+".json"))
                or spec["seed"] != verified["seed"] or spec["sha"]!=core.sha(f)
                or not spec["passed"] or max(spec["yaw_over_02"],spec["center_over_005"])>=.01*len(x)
                or x.shape!=(spec["rows"], fm.WIDTH+2) or not torch.isfinite(x).all()
                or x[:,-2:].abs().max()>1.00001):
            raise ValueError("Changed sensor checks or labels")
        rows.append(x)
    prior = read(root/drive.BASE/"result.json")
    if p["prior"]!=core.sha(root/drive.BASE/"result.json"):
        raise ValueError("Wrong baseline")
    for seed in bc.SEEDS:
        name = f"{seed}-geometry"
        if core.sha(root/BASE/(name+".pt"))!=original["fit"][name]["sha"]:
            raise ValueError("Baseline changed")
    plan = dict(version=fm.VERSION, dev=DEV, sources=audit, audit_sha=core.sha(file),
                prior=core.sha(root/BASE/"result.json"), recipes=list(RECIPES), seeds=list(bc.SEEDS),
                steps=STEPS, batch=BATCH, role="development_only", test="sealed",
                hashes={k:core.sha(Path(__file__).with_name(k)) for k in FILES if k.endswith(".py")})
    return plan, rows, original, prior


def fit(head, shards, seed, recipe, run, done):
    if len(shards)!=4 or not all(v.shape[1]==fm.WIDTH+2 for v in shards):
        raise ValueError("Need 4 matched pools")
    device = shards[0].device
    generator = torch.Generator(device=device).manual_seed(seed+45000)
    opt = torch.optim.AdamW(head.parameters(),lr=.0015,weight_decay=1e-5)
    values = []
    for step in range(STEPS):
        if step%64==0:
            run.check()
        batch = torch.cat([v[torch.randint(len(v),(BATCH//4,),generator=generator,device=device)]
                           for v in shards])
        output = head(observation(batch[:,:-2],recipe))
        loss = (output-batch[:,-2:]).square().mean()
        opt.param_groups[0]["lr"] = .0015*(1.-.9*step/(STEPS-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        values.append(loss.detach())
        run.state.update(supervised_updates=done+step+1, student_updates=done+step+1)
    head.eval()
    losses = torch.stack(values)
    if not torch.isfinite(losses).all() or any(not torch.isfinite(p).all() for p in head.parameters()):
        raise ValueError("Diverged")
    return dict(batches=STEPS,batch=BATCH,start=float(losses[:32].mean()),
                end=float(losses[-32:].mean()),perturbed=0)


def steering(path, student, plan, fitted, n, device):
    seed, recipe = path.stem.split("-")
    if (int(seed) not in bc.SEEDS or recipe not in RECIPES or core.sha(path)!=fitted[path.stem]["sha"]
            or plan["hashes"]["point_face.py"]!=core.sha(Path(__file__))
            or plan["sources"]["code"]!=fm.code()):
        raise ValueError("Incorrect steering model")
    obj = load(path)
    if (obj["version"]!=fm.VERSION or obj["seed"]!=int(seed) or obj["recipe"]!=recipe
            or obj["prior"]!=plan["prior"] or obj["audit_sha"]!=plan["audit_sha"]):
        raise ValueError("Mismatched frozen controller")
    head = network().to(device)
    head.load_state_dict(obj["head"],strict=True)
    return Steering(student,head,recipe,n,device).eval()


def aligned(before, after, change):
    old = set(np.flatnonzero(before["aligned"]>=0).tolist())
    new = set(np.flatnonzero(after["aligned"]>=0).tolist())
    passed = len(new)>len(old) and not any(change["new_events"].values())
    return dict(gain=sorted(new-old),loss=sorted(old-new),passed=passed)


def study(run):
    root = run.root
    dest = root/run.name
    dest.mkdir()
    run.archive(FILES)
    run.status(stage="face_check")
    plan, data, original, prior = prepare(root,run.check)
    save(dest/"protocol.json",plan)
    with reserve():
        env, alg = core.build("student",96,bc.SEEDS[0],train=False)
    raw = alg.get_policy()
    rates = env.p.rates[0].clone()
    if (not torch.equal(env.ready.cpu(),torch.tensor(original["plan"]["train"]["home"]))
            or not torch.equal(env.p.limits.cpu(),torch.tensor(original["plan"]["train"]["limits"]))
            or not torch.equal(rates.cpu(),torch.tensor(original["plan"]["train"]["rates"]))):
        raise ValueError("Different unit calibration")
    parts = [v.to(rates.device) for v in data]
    fitted = {}
    completed = 0
    for seed in bc.SEEDS:
        for recipe in RECIPES:
            key = f"{seed}-{recipe}"
            run.status(stage="face_fit",current=key,completed=completed)
            torch.manual_seed(seed)
            model = network().to(rates.device)
            stats = fit(model,parts,seed,recipe,run,completed)
            path = dest/(key+".pt")
            save_weights(path, dict(head=model.state_dict(),version=fm.VERSION,seed=seed,
                                    recipe=recipe,prior=plan["prior"],audit_sha=plan["audit_sha"]))
            obj = load(path)
            if any(not torch.equal(obj["head"][k],v.cpu()) for k,v in model.state_dict().items()):
                raise ValueError("Head save failed")
            completed += STEPS
            fitted[key] = dict(**stats,sha=core.sha(path))
            save(dest/"fitted.json",fitted)
            run.status(supervised_updates=completed, student_updates=completed, completed=completed)
    report = dict(plan=plan,fit=fitted,ground={},contact={},entry={},paired={},switch={},new_tips={},
                  vs_center={},test="sealed",student_updates=completed,supervised_updates=completed,ppo_updates=0)
    reference = None
    for seed in bc.SEEDS:
        base = f"{seed}-geometry"
        body = drive.bind(raw,root/BASE,base,original["plan"],original["fit"],prior,rates)
        for recipe in ("geometry",*RECIPES):
            key = f"{seed}-{recipe}"
            run.status(stage="face_ground",current=key)
            actor = (body if recipe=="geometry" else
                     steering(dest/(key+".pt"),body,plan,fitted,96,rates.device))
            with patch.object(bc,"DEV",DEV):
                rows = bc.ground(run,actor,env,dest,key,reference)
            trace = dest/(key+".npz")
            reference = reference or trace
            report["ground"][key] = bc.summarize(rows)
            report["contact"][key] = lift.contacts(trace,rows)
            with np.load(trace) as z:
                entry = entry_audit.evaluate(z)
                if recipe!="geometry":
                    first = actor.first.cpu().numpy()
                    report["switch"][key] = np.where(first<z["steps"],first,-1).tolist()
            report["entry"][key] = {k:int((v>=0).sum()) for k,v in entry.items()}
            if recipe=="geometry":
                baseline, original_entry = rows, entry
            else:
                item = lift.compare(baseline,rows)
                item["alignment"] = aligned(original_entry,entry,item)
                report["paired"][key] = item
                if item["new_events"]["tipped"]:
                    report["new_tips"][key] = item["new_events"]["tipped"]
                if recipe=="center":
                    control, center_entry = rows, entry
                else:
                    change = lift.compare(control,rows)
                    change["alignment"] = aligned(center_entry,entry,change)
                    report["vs_center"][key] = change
                    if change["new_events"]["tipped"]:
                        report["new_tips"][key+"_vs_center"] = change["new_events"]["tipped"]
            for field in ("ground","contact","paired","entry","vs_center","switch"):
                save(dest/(field+".json"),report[field])
            if report["new_tips"]:
                save(dest/"result.json",report)
                return "face_new_tip"
    def passed(selector):
        return all(selector(report[section][f"{seed}-face"]) for seed in bc.SEEDS
                   for section in ("paired","vs_center"))
    report["alignment_pass"] = passed(lambda r: r["alignment"]["passed"])
    report["lift_pass"] = passed(lambda r: r["lift_passed"])
    report["task_pass"] = passed(lambda r: r["passed"])
    save(dest/"result.json",report)
    return "recorded_face_diagnostic"


if __name__ == "__main__":
    torch.set_num_threads(2)
    root, = sys.argv[1:]
    Run(root,"bc06",2400).execute(study)
