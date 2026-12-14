"""3.3.12-P9. Fit point-cloud wheel controls only after measured teacher transport."""
from pathlib import Path
import sys

import torch
from torch import nn

from harbor.pointgoal import core,evaluation
from tacdex.geometry import box_features
from . import transport_gate_points as gate
from .evidence import read,save
from .learn import load, save as weights
from .night import Run


JOB = "transportFit01"
SEED = 4362103
DEV = 4362203
STEPS = 1024
LR = .003
BATCH = 256
RECIPES = ("anchors","combined")
VERSION = gate.VERSION
DIM = 34
FILES = list(dict.fromkeys(gate.full.collect.FILES+["transport_gate_points.py","transport_fit_points.py",
         "full_targets.py","phase_measure.py","face_measure.py","point_demos.py","learn.py"]))


def projections(centers, axes):
    """Use measured displacement in the current base frame. The box is pi-symmetric."""
    box,goal = centers.unbind(1)
    lines = axes[:,:,:2,0]
    yaw = torch.atan2(lines[:,:,1],lines[:,:,0])
    diff = 2.*(yaw[:,1]-yaw[:,0])
    c,s = diff.cos(),diff.sin()
    change = .5*torch.atan2(s,c)
    a,b = change.cos(),change.sin()
    dx,dy,dz = (goal-box).unbind(1)
    bx,by,bz = box.unbind(1)
    # Target center relative to the present center rotated through the observed change of yaw.
    rx = goal[:,0] - (a*bx-b*by)
    ry = goal[:,1] - (b*bx+a*by)
    terms = [bx,by,bz,goal[:,0],goal[:,1],goal[:,2],dz*5.,a,b,c,s,change,
             (2*yaw[:,0]).sin(),(2*yaw[:,0]).cos()]
    for x,y in ((dx,dy),(rx,ry)):
        r = (x.square()+y.square()).sqrt()
        f = -y/r.clamp_min(.025)
        l = x/r.clamp_min(.025)
        terms.extend([x,y,r,l,f,l*f,f.abs(),(x*10.).tanh(),(y*10.).tanh(),(r*10.).tanh()])
    return torch.stack(terms,1).clamp(-4.,4.)


def inputs(cloud, null=False):
    if tuple(cloud.shape[1:])!=(2,128,6):
        raise ValueError("Need both measured point clouds")
    _,centers,_,axes = box_features(cloud.half().float(),poses=True)
    actual = projections(centers,axes)
    if not null:
        return actual
    return actual,projections(centers[:,[0,0]],axes[:,[0,0]])


class Policy(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Linear(DIM,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,2),nn.Tanh())


def prepare(root):
    proof = read(root/gate.CHECK)
    if (not proof["passed"] or proof!=gate.inspect(root) or proof["role"]!="train_only"
            or set(proof["pools"])!=set(gate.full.collect.JOBS) or proof["test"]!="sealed"):
        raise ValueError("Teacher motion gate incomplete")
    if (DEV in evaluation.SEEDS.values() or DEV in [x["seed"] for x in proof["pools"].values()]
            or any(f.parent.name!="bc10" and read(f).get("dev")==DEV for f in root.glob("bc*/protocol.json"))):
        raise ValueError("Repeated transport trial")
    return dict(version=VERSION,role="train_only",test="sealed",gate=core.sha(root/gate.CHECK),
        seed=SEED,dev=DEV,updates=STEPS,batch=BATCH,lr=LR,hidden=[64,64],features=DIM,recipes=list(RECIPES),
        data={k:r["checker"] for k,r in proof["pools"].items()},
        model=core.digest(),code={k:core.sha(Path(__file__).with_name(k)) for k in FILES if k.endswith(".py")})


@torch.no_grad()
def dataset(root,name,report,device,check):
    raw = load(root/name/"examples.pt")
    parts,extra = [],[]
    for row in report["entries"]:
        first = row["offset"]+row["stop"]+gate.AGE
        last = row["offset"]+row["n"]
        if first<last:
            section = raw[first:last]
            parts.append(section)
            extra.append(torch.full((len(section),),row["extra"],dtype=torch.bool))
    data = torch.cat(parts)
    flags = torch.cat(extra)
    if (len(data)!=report["movement_frames"] or len(raw)!=report["entries"][-1]["offset"]+report["entries"][-1]["n"]
            or not torch.isfinite(data).all() or not flags.any() or flags.all()):
        raise ValueError("Truncated or unbalanced training shard")
    features,blind = [],[]
    for chunk in data.split(256):
        check()
        x,x0 = inputs(chunk[:,:1536].reshape(-1,2,128,6).to(device),True)
        features.append(x)
        blind.append(x0)
    result = dict(x=torch.cat(features),blank=torch.cat(blind),y=data[:,-2:].float().to(device),extra=flags.to(device))
    if (result["x"].shape!=(len(data),DIM) or not torch.isfinite(result["x"]).all()
            or not torch.isfinite(result["blank"]).all() or result["y"].abs().max()>1.):
        raise ValueError("Nonfinite or invalid point features")
    return result


def rows(data,hold,recipe):
    if recipe not in RECIPES or (hold is not None and hold not in data):
        raise ValueError("Invalid episode split")
    names = [k for k in data if k!=hold]
    x,y,extra = [torch.cat([data[k][field] for k in names]) for field in ("x","y","extra")]
    if recipe=="anchors":
        return x[~extra],y[~extra]
    return x,y


def fit(x,y,check,report):
    device = x.device
    torch.manual_seed(SEED)
    generator = torch.Generator(device=device).manual_seed(SEED)
    policy = Policy().to(device)
    optimizer = torch.optim.AdamW(policy.parameters(),lr=LR)
    progress = []
    for k in range(STEPS):
        if k%64==0:
            check()
        ids = torch.randint(len(y),(BATCH,),device=device,generator=generator)
        loss = (policy(x[ids])-y[ids]).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if (k+1)%256==0:
            report(k+1)
            if not torch.isfinite(loss):
                raise ValueError("Unstable wheel training")
            progress.append(float(loss.detach()))
    if any(not torch.isfinite(v).all() for v in policy.parameters()):
        raise ValueError("Unstable weights")
    return policy.eval(),progress


def passes(measured,stopped,null):
    return bool(len(measured)==len(stopped)==len(null)==2 and all(
            0<=a<=.8*b and b>0 for a,b in zip(measured,stopped,strict=True))
            and sum(measured)<sum(null))


@torch.no_grad()
def compare(policy,part):
    x,y = part["x"],part["y"]
    def mae(pred):
        return (pred-y).abs().mean(0).tolist()
    policy_mae = mae(policy(x))
    stopped = mae(torch.zeros_like(y))
    blind = mae(policy(part["blank"]))
    return dict(n=len(y),mae=policy_mae,park=stopped,blind=blind,
                passed=passes(policy_mae,stopped,blind))

def study(run):
    root = run.root
    run.status(stage="validate_transport")
    spec = prepare(root)
    folder = root/run.name
    folder.mkdir()
    run.archive(FILES)
    save(folder/"protocol.json",spec)
    device = torch.device("cuda:0")
    pools = read(root/gate.CHECK)["pools"]
    data = {}
    manifest = {}
    for source in gate.full.collect.JOBS:
        run.status(stage="transport_observations",source=source)
        values = dataset(root,source,pools[source],device,run.check)
        cache = folder/(source+".pt")
        weights(cache,{k:v.cpu() for k,v in values.items()})
        copy = load(cache)
        if not all(torch.equal(v.cpu(),copy[k]) for k,v in values.items()):
            raise ValueError("Failed to check point features")
        data[source] = values
        manifest[source] = dict(frames=len(values["x"]),from_pivot=int(values["extra"].sum()),
                                sha=core.sha(cache))
    n = 0
    outcome = dict(plan=spec,manifest=manifest,folds={},full={},admitted=[],
                   test="sealed",supervised_updates=0,student_updates=0,ppo_updates=0)
    for held in [*data,None]:
        for recipe in RECIPES:
            if held is None and recipe not in outcome["admitted"]:
                continue
            run.check()
            key = f"{recipe}-"+(held or "all")
            run.status(stage="transport_fit",current=key)
            x,y = rows(data,held,recipe)
            def count(steps):
                run.status(supervised_updates=n+steps,student_updates=n+steps)
            model,progress = fit(x,y,run.check,count)
            n += STEPS
            target = folder/(key+".pt")
            weights(target,dict(version=VERSION,recipe=recipe,held=held,gate=spec["gate"],
                                 model={k:v.cpu() for k,v in model.state_dict().items()}))
            obj = load(target)
            if not all(torch.equal(obj["model"][k],v.cpu()) for k,v in model.state_dict().items()):
                raise ValueError("Changed point transport weights")
            info = dict(held=held,recipe=recipe,train_rows=len(y),updates=STEPS,loss=progress,
                        sha=core.sha(target))
            if held is not None:
                outcome["folds"][key] = dict(**info,validation=compare(model,data[held]))
            else:
                outcome["full"][recipe] = info
            outcome.update(supervised_updates=n,student_updates=n)
            save(folder/"result.json",outcome)
        if len(outcome["folds"])==len(data)*len(RECIPES):
            outcome["admitted"] = [name for name in RECIPES if all(
                outcome["folds"][name+"-"+k]["validation"]["passed"] for k in data)]
    if set(outcome["full"])!=set(outcome["admitted"]):
        raise ValueError("Mismatched calibration and final fits")
    save(folder/"result.json",outcome)
    return "transport_models_ready" if outcome["admitted"] else "transport_calibration_failed"


if __name__=="__main__":
    torch.set_num_threads(2)
    Run(sys.argv[1],JOB,1300).execute(study)
