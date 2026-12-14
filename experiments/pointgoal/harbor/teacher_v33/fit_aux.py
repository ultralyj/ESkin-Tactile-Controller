"""3.3.10-L2. Same observed turn features and exact same training budget, auxiliary error on/off."""
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

from harbor.pointgoal.core import sha
from . import approach, brake, error_labels, fit_more, ranker
from .evidence import read, save
from .learn import load, save as weights
from .night import Run
from .turn import NAMES


VERSION = error_labels.VERSION
ARMS = ("binary", "distance")
FILES = list(dict.fromkeys(fit_more.FILES + ["error_labels.py","fit_aux.py"]))
WIDTH = 22
INDEX = tuple(NAMES.index(k) for k in (
    "forward_command", "seconds_left", "post_turn_side_m", "post_turn_depth_m", "height_m",
    "shift_z_m", "lateral_box_offset_m", "box_to_goal_xy_m", "side_pitch", "roll_error",
    "relative_height_m","relative_height_change_m"))


def identity():
    return {k:sha(Path(__file__).with_name(k)) for k in FILES if k.endswith(".py")}


def design(x):
    base = approach.design(x)[0]
    v,t,side,depth,h,dz,center,dist,pitch,roll,relative,slip = x[:, INDEX].unbind(1)
    extra = torch.stack((v,(t-7.)/4.,side/.12,side.abs()/.12,depth/.2,(h-.61)/.06,
                         (dz+.07)/.07,center/.035,(dist-.45)/.30,pitch/.10,
                         roll/.10,roll.abs()/.10,(relative+.335)/.025,slip/.002),1)
    return torch.cat((base,extra.clamp(-2.,2.)),1)


class Selector(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("allowed",torch.tensor(approach.ONLY_PIVOT,dtype=torch.bool))
        self.register_buffer("cut",torch.tensor(1.1))
        self.head=nn.Sequential(nn.Linear(WIDTH,24),nn.SiLU(),nn.Linear(24,5))

    def forward(self, x):
        return self.head(design(x))

    def rank(self, x):
        gain, harm, anchor = self(x)[:,:3].sigmoid().unbind(1)
        value = (gain*(1.-anchor)-.8*harm).masked_fill(~brake.permitted(x),-2.)
        return value[:,None].expand(-1,5).masked_fill(~self.allowed,-2.)

    select = approach.Approach.select


def fit(x,y,allowed,seed,check,mode):
    if mode not in ARMS or y.shape!=(len(x),13) or allowed.tolist()!=approach.ONLY_PIVOT:
        raise ValueError("Incompatible treatment, action, or training panel")
    torch.manual_seed(seed)
    net = Selector().to(x.device)
    z = design(x)
    truth = y[:,[1,6,10]]
    distance = y[:,11:]
    cnt = truth.sum(0).clamp_min(1.)
    pos = ((len(y)-cnt)/cnt).clamp(1.,15.).sqrt()
    weights = .75+.5*torch.rand(len(x),1,device=x.device)
    weights = weights*truth.new_tensor([1.,.8,2.])
    opt = torch.optim.AdamW(net.parameters(),lr=.012,weight_decay=.02)
    trace = []
    for step in range(ranker.STEPS):
        if step%16==0:
            check()
        out = net.head(z)
        bce = F.binary_cross_entropy_with_logits(out[:,:3],truth,pos_weight=pos,reduction="none")
        loss = (bce*weights).mean()+.0005*sum(layer.weight.square().sum() for layer in (net.head[0],net.head[-1]))
        if mode=="distance":
            loss = loss + (out[:,3:].sigmoid()-distance).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if step in (0,ranker.STEPS-1):
            trace.append(float(loss.detach()))
    return net.eval(),trace


def choose(scores):
    possible = {}
    for mode in ARMS:
        pair = [scores[mode][k]["out_of_fold"] for k in ranker.MODEL_FILES]
        if all(fit_more.eligible(r) and r["good"]>old for r,old in zip(pair,(35,39),strict=True)):
            possible[mode] = (min(r["good"] for r in pair),-max(r["chosen"] for r in pair),int(mode=="binary"))
    return max(possible,key=possible.get) if possible else None


def restore(path,device):
    obj = load(path)
    if (obj["version"]!=VERSION or obj["identity"]!=identity() or obj["seed"] not in ranker.SEEDS
            or obj["mode"] not in ARMS or path.parent.name!=obj["mode"]
            or path.name!=ranker.MODEL_FILES[ranker.SEEDS.index(obj["seed"])]
            or obj["controller"]!=brake.VERSION or tuple(obj["features"])!=NAMES):
        raise ValueError("Incompatible model")
    net = Selector()
    net.load_state_dict(obj["state"],strict=True)
    if (net.allowed.tolist()!=approach.ONLY_PIVOT or not 0<float(net.cut)<1.101
            or any(not p.isfinite().all() for p in net.parameters())):
        raise ValueError("Invalid model parameters")
    return net.eval().to(device),obj


def inspect(root):
    folder = root/"fit10"
    fit_report = read(folder/"fit.json")
    source,y,digest = error_labels.verified(root)
    if (fit_report["labels"]!=digest or fit_report["identity"]!=identity()
            or fit_report["info"]!=source["info"] or fit_report["test"]!="sealed"
            or fit_report["version"]!=VERSION or fit_report["ppo_updates"]
            or fit_report["selected"]!=choose(fit_report["results_by_recipe"])
            or fit_report["controller"]!=brake.VERSION):
        raise ValueError("Training protocol mismatch")
    total = 0
    split = torch.randperm(len(y),generator=torch.Generator().manual_seed(3230711)) % ranker.FOLDS
    for mode in ARMS:
        for name in ranker.MODEL_FILES:
            path = folder/mode/name
            row = fit_report["results_by_recipe"][mode][name]
            model,info = restore(path,"cpu")
            trace = path.with_suffix(".pt.folds")
            proof = load(trace)
            threshold,curve = ranker.calibrate(proof["scores"],y)
            with torch.no_grad():
                whole = model.rank(source["x"])
            if (row["sha"]!=sha(path) or row["folds_sha"]!=sha(trace)
                    or row["seed"]!=info["seed"] or info["labels"]!=digest
                    or not torch.equal(proof["fold"],split) or not torch.equal(proof["targets"],y)
                    or row["curve"]!=curve or abs(float(model.cut)-threshold)>1e-6
                    or ranker.quality(proof["scores"],y,threshold)!=row["out_of_fold"]
                    or ranker.quality(whole,y,threshold)!=row["train"]
                    or row["supervised_updates"]!=(ranker.FOLDS+1)*ranker.STEPS):
                raise ValueError("Inconsistent fitted model or held-out calibration")
            total += row["supervised_updates"]
    if total!=fit_report["supervised_updates"] or total!=4608:
        raise ValueError("Fit count changed")
    return fit_report


def train(run):
    root = run.root
    folder = root/run.name
    folder.mkdir()
    run.archive(FILES)
    run.status(stage="verify_auxiliary_labels")
    src,y,digest = error_labels.verified(root)
    prior = fit_more.inspect(root)
    baseline = [prior["results_by_recipe"]["base"][k]["out_of_fold"]["good"] for k in ranker.MODEL_FILES]
    if baseline!=[35,39] or prior["info"]!=src["info"] or ranker.STEPS!=192 or ranker.FOLDS!=5:
        raise ValueError("Previous model or budget changed")
    spec = dict(version=VERSION,controller=brake.VERSION,gate=prior["gate"],labels=digest,identity=identity(),
          info=src["info"],models=list(ranker.MODEL_FILES),reference=baseline,test="sealed",ppo_updates=0)
    save(folder/"protocol.json",spec)
    results = {}
    x,y = src["x"].cuda(),y.cuda()
    total = 0
    for mode in ARMS:
        (folder/mode).mkdir()
        results[mode] = {}
        for name,seed in zip(ranker.MODEL_FILES,ranker.SEEDS,strict=True):
            run.status(stage="fit_auxiliary",mode=mode,seed=seed)
            def worker(xx,yy,allowed,rng,check):
                return fit(xx,yy,allowed,rng,check,mode)
            net, report, proof = ranker.fit_one(x,y,src["info"],seed,run.check,worker)
            total += report["supervised_updates"]
            run.status(supervised_updates=total,calibration=report["out_of_fold"])
            path = folder/mode/name
            trace = path.with_suffix(".pt.folds")
            weights(path,dict(state=net.state_dict(),version=VERSION,controller=brake.VERSION,
                         identity=identity(),features=NAMES,mode=mode,seed=seed,labels=digest))
            weights(trace,proof)
            restored,_ = restore(path,"cpu")
            with torch.no_grad():
                torch.testing.assert_close(net.rank(src["x"]),restored.rank(src["x"]),rtol=0,atol=0)
            results[mode][name] = dict(**report,sha=sha(path),folds_sha=sha(trace))
            save(path.with_suffix(".pt.json"),results[mode][name])
    candidate = choose(results)
    save(folder/"fit.json",dict(**spec,results_by_recipe=results,selected=candidate,supervised_updates=total))
    inspect(root)
    return "aux_candidate" if candidate else "aux_declined"


if __name__=="__main__":
    root, = sys.argv[1:]
    torch.set_num_threads(2)
    Run(root,"fit10",1200).execute(train)
