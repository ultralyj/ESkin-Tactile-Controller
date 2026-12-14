"""3.3.11-P6. Closed-form conditional joint trajectories. Split by training pool."""
from pathlib import Path
import sys

import torch

from harbor.pointgoal.core import sha
from . import phase_measure as pm
from .evidence import read, save
from .learn import load, save as save_weights

CACHE = "phase-profiles"
ALPHA = .1
LENGTH = pm.WARM+1+pm.HORIZON
MISS = .75


def basis(sensor, posture):
    if sensor.ndim!=2 or sensor.shape[1]!=7:
        raise ValueError("Need a 7-dimensional camera measurement")
    _,bearing,face,_,width,height,depth = sensor.unbind(1)
    items = [(width-.40)/.1,(height-.60)/.08,(depth-.40)/.10]
    if not posture:
        items += [bearing/.010,face/.060]
    linear = [v.clamp(-2.,2.) for v in items]
    terms = [linear[i]*b for i in range(len(linear)) for b in linear[i:]]
    return torch.stack([torch.ones_like(width),*linear,*terms],1)


def fit(values):
    x = torch.cat([v["x"] for v in values]).double()
    y = torch.cat([v["y"] for v in values]).double()
    if (y.shape!=(len(x), LENGTH,12) or not torch.isfinite(y).all()
            or not torch.isfinite(x).all() or x.device.type!="cpu"):
        raise ValueError("Need complete training arm profiles on CPU")
    result = dict(average=y.mean(0).float())
    for key,pre,labels in (("prepare",True,y[:,:pm.WARM+1]),
                           ("grasp",False,y[:,pm.WARM+1:])):
        z = basis(x,pre)
        penalty = ALPHA*torch.eye(z.shape[1],dtype=z.dtype)
        penalty[0,0] = 0.
        weights = torch.linalg.solve(z.T@z+penalty,z.T@labels.flatten(1))
        if not torch.isfinite(weights).all():
            raise ValueError("Singular or nonfinite solution")
        result[key] = weights.reshape(z.shape[1],labels.shape[1],12).transpose(0,1).float().contiguous()
    return result


def cross(items):
    result = {}
    if set(items)!=set(pm.fm.SOURCES) or len(items)!=4:
        raise ValueError("Leave one complete training pool out")
    for job, hold in items.items():
        coef = fit([v for k,v in items.items() if k!=job])
        info = {}
        for key,pre,ticks in (("prepare",True,slice(0,pm.WARM+1)),
                             ("grasp",False,slice(pm.WARM+1,LENGTH))):
            z = basis(hold["x"],pre)
            weights = coef[key]
            prediction = (z@weights.transpose(0,1).flatten(1)).reshape(len(z),-1,12)
            target = hold["y"][:,ticks]
            error = (prediction-target).abs()
            plain = (target-coef["average"][ticks]).abs()
            if not torch.isfinite(error).all() or not plain.mean()>0:
                raise ValueError("Invalid reference error")
            info[key] = dict(mean_rad=float(error.mean()), constant_rad=float(plain.mean()),
                             ratio=float(error.mean()/plain.mean()), maximum_rad=float(error.max()),
                             per_joint_rad=error.mean((0,1)).tolist())
        result[job] = dict(n=len(hold["x"]),**info,passed=info["grasp"]["ratio"]<MISS)
    return result


def verified(root):
    path = root/pm.CACHE/"verified.json"
    report = read(path)
    if (report["version"]!=pm.VERSION or report["role"]!="train_only" or report["test"]!="sealed"
            or not report["passed"] or report["code"]!=pm.source() or report["thresholds"]!=pm.LIMITS
            or report["horizon"]!=pm.HORIZON or set(report["jobs"])!=set(pm.fm.SOURCES)):
        raise ValueError("Missing or unsuccessful timing audit")
    items = {}
    for job in pm.fm.SOURCES:
        item = report["jobs"][job]
        dest = path.parent/(job+".pt")
        source = root/pm.fm.prefix_audit.CHECKS/(job+".json")
        facts = read(source)
        check = pm.audit(item["entries"])
        if (facts["role"]!="train" or facts["seed"]!=item["seed"] or not check["passed"]
            or check!=item["summary"] or item["sha"]!=sha(dest) or item["verifier"]!=sha(source)
            or facts["hashes"]!=item["input_sha"] or facts["sources"]!=[v["source"] for v in item["entries"]]
            or any(sha(root/job/k)!=v for k,v in facts["hashes"].items())):
            raise ValueError("Changed or ineligible train pool")
        values = load(dest)
        if len(values["x"])!=check["n"]:
            raise ValueError("Not all samples retained")
        items[job] = values
    return items, sha(path)


def validate(root):
    target = root/CACHE
    manifest = read(target/"fit.json")
    items, source = verified(root)
    if (manifest["inputs"]!=source or manifest["implementation"]!=sha(Path(__file__))
            or manifest["test"]!="sealed" or manifest["version"]!=pm.VERSION or manifest["penalty"]!=ALPHA
            or not manifest["passed"] or manifest["folds"]!=cross(items)
            or manifest["profiles"]!=sha(target/"profiles.pt") or manifest["supervised_updates"]):
        raise ValueError("Unregistered profile or missed prediction threshold")
    obj = load(target/"profiles.pt")
    actual = fit(list(items.values()))
    if set(actual)!=set(obj) or any(not torch.equal(obj[k],v) for k,v in actual.items()):
        raise ValueError("Profile does not match verified examples")
    return obj,manifest


def run(root):
    target = root/CACHE
    if target.exists():
        raise ValueError("Profile fit already recorded")
    items, source = verified(root)
    folds = cross(items)
    passed = all(r["passed"] for r in folds.values())
    target.mkdir()
    digest = None
    if passed:
        obj = fit(list(items.values()))
        save_weights(target/"profiles.pt",obj)
        digest = sha(target/"profiles.pt")
    save(target/"fit.json",dict(version=pm.VERSION,implementation=sha(Path(__file__)),inputs=source,
         test="sealed",role="train_only",penalty=ALPHA,folds=folds,passed=passed,profiles=digest,
         supervised_updates=0,closed_form_full_fits=int(passed)))
    if passed:
        validate(root)
    for name,r in folds.items():
        print(name,r["n"],r["passed"],*[r["grasp"][v] for v in ("mean_rad","constant_rad","ratio")])


if __name__=="__main__":
    torch.set_num_threads(2)
    run(Path(sys.argv[1]))
