"""3.3.6-L1. Equal-budget selector fits after independent action verification.

No observation from a policy, development or test pool enters the fitting table.
Models with no admissible calibration point retain the reject-all threshold.
"""
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from torch import nn

from harbor.pointgoal.core import sha
from . import approach, bounded_rank as old, brake, fast_gate, fast_pool, ranker
from .approach import design as base_design
from .evidence import read, save
from .learn import load, save as weights
from .night import Run
from .turn import NAMES

VERSION = "3.3.6-L1"
RECIPES = ("base", "load")
FILES = fast_pool.FILES + ["fast_gate.py", "turn_resume.py", "fit_more.py"]
EXTRA = tuple(NAMES.index(k) for k in (
    "forward_command", "seconds_left", "lateral_box_offset_m", "roll_error",
    "height_m", "post_turn_depth_m", "relative_height_change_m", "min_relative_speed_m_s",
))


def expanded(x):
    basic, region = base_design(x)
    v, left, offset, roll, height, depth, dz, speed = x[:, EXTRA].unbind(1)
    extra = torch.stack((v, (left-6.)/5., offset/.035, roll/.1,
                         (height-.6)/.1, depth/.25, dz/.002, speed/.025), 1)
    return torch.cat((basic, extra.clamp(-2., 2.)), 1), region


class Load(nn.Module):
    """Fixed physical scales and one linear map. Selection remains in brake.permitted."""
    def __init__(self):
        super().__init__()
        self.register_buffer("allowed",torch.tensor(approach.ONLY_PIVOT,dtype=torch.bool))
        self.register_buffer("cut",torch.tensor(1.1))
        self.head=nn.Linear(16,3)

    def forward(self,x):
        return self.head(expanded(x)[0])

    rank = old.Bounded.rank
    select = approach.Approach.select


def load_fold(x,y,allowed,seed,check):
    # Reuse the exact loss, optimiser and training loop. The run has one thread
    # driving the fit and the two bindings are restored before evaluation.
    with patch.object(approach,"Approach",Load), patch.object(approach,"design",expanded):
        return approach.fit_fold(x,y,allowed,seed,check)


def identity():
    return {k:sha(Path(__file__).with_name(k)) for k in FILES if k.endswith(".py")}


def eligible(row):
    return (0 < row["threshold"] <= 1 and row["harm"] == 0 and row["anchors"] <= 1
            and 0 < row["good"] <= row["chosen"] <= 2*row["good"])


def choose(results):
    valid = {}
    for recipe in RECIPES:
        rows = [results[recipe][name]["out_of_fold"] for name in ranker.MODEL_FILES]
        if all(map(eligible,rows)):
            valid[recipe]=(min(r["good"] for r in rows),-max(r["anchors"] for r in rows),
                           -max(r["chosen"] for r in rows),int(recipe=="base"))
    return max(valid,key=valid.get) if valid else None


def restore(path,device):
    obj = load(path)
    if (obj["version"]!=VERSION or obj["controller"]!=brake.VERSION
            or obj["identity"]!=identity() or obj["recipe"] not in RECIPES
            or obj["gate"]!=fast_gate.JOB or tuple(obj["features"])!=NAMES
            or obj["seed"] not in ranker.SEEDS or path.name!=ranker.MODEL_FILES[ranker.SEEDS.index(obj["seed"])]
            or obj["recipe"]!=path.parent.name):
        raise ValueError("Unknown or changed fitted selector")
    net=(Load if obj["recipe"]=="load" else old.Bounded)()
    net.load_state_dict(obj["model"],strict=True)
    if (net.allowed.tolist()!=approach.ONLY_PIVOT or not 0<float(net.cut)<1.101
            or not all(torch.isfinite(p).all() for p in net.parameters())):
        raise ValueError("Invalid scores or policy mask")
    return net.eval().to(device),obj["seed"]


def inspect(root):
    path=root/"fit06"
    report=read(path/"fit.json")
    table,plan=fast_gate.authorized(root)
    if (report["version"]!=VERSION or report["gate"]!=fast_gate.JOB or report["identity"]!=identity()
            or report["info"]!=table["info"] or report["training_sha"]!=plan["training_sha"]
            or report["controller"]!=brake.VERSION or report["selected"]!=choose(report["results_by_recipe"])
            or report["test"]!="sealed" or report["ppo_updates"]!=0):
        raise ValueError("Incomplete or unauthorised fit")
    total=0
    for recipe,items in report["results_by_recipe"].items():
        for name,seed in zip(ranker.MODEL_FILES,ranker.SEEDS,strict=True):
            f=path/recipe/name
            facts=items[name]
            traces=f.with_suffix(".pt.folds")
            if (facts["sha"]!=sha(f) or facts["folds_sha"]!=sha(traces)
                    or facts["seed"]!=seed or load(f)["training_sha"]!=plan["training_sha"]):
                raise ValueError("Modified parameters or calibration evidence")
            net,_=restore(f,"cpu")
            proof=load(traces)
            target=table["y"]
            check_fold=torch.randperm(len(target),generator=torch.Generator().manual_seed(3230711))%ranker.FOLDS
            cut,curve=ranker.calibrate(proof["scores"],target)
            if (not torch.equal(proof["targets"],target) or not torch.equal(proof["fold"],check_fold)
                    or abs(float(net.cut)-cut)>1e-6 or curve!=facts["curve"]
                    or ranker.quality(proof["scores"],target,cut)!=facts["out_of_fold"]
                    or facts["supervised_updates"]!=(ranker.FOLDS+1)*ranker.STEPS):
                raise ValueError("Wrong training partition or calibration")
            total+=facts["supervised_updates"]
    if set(report["results_by_recipe"])!=set(RECIPES) or report["supervised_updates"]!=total:
        raise ValueError("Incomplete fit accounting")
    return report


def models(path,device):
    if path.name!="fit06":
        raise ValueError("Not a registered expanded fit")
    report=inspect(path.parent)
    recipe=report["selected"]
    if recipe is None:
        raise ValueError("No model qualified")
    return [restore(path/recipe/name,device)[0] for name in ranker.MODEL_FILES],{
           **report, "results":report["results_by_recipe"][recipe]}


def fixed_comparisons(root,x,y,start):
    """Old frozen selectors on the new training rows. Never tune them."""
    with torch.no_grad():
        pair,_=old.models(root/"fit04","cpu")
        values={}
        xx,yy=x[start:],y[start:]
        for name,model in zip(ranker.MODEL_FILES,pair,strict=True):
            values[name]=ranker.quality(model.rank(xx), yy, float(model.cut))
        rule=xx.new_full((len(xx),5),-2.)
        rule[:,1]=(xx[:,NAMES.index("turn_command")]<0).float()
        values["opposite"]=ranker.quality(rule,yy,.5)
        return values


def train(run):
    run.status(stage="checking_expanded_action")
    table,plan=fast_gate.authorized(run.root)
    dest=run.root/run.name
    dest.mkdir()
    run.archive(FILES)
    meta=table["info"]
    x,y=table["x"],table["y"]
    start=meta["initial_rows"]
    save(dest/"training_sources.json",meta)
    reference=fixed_comparisons(run.root,x,y,start)
    policy=dict(version=VERSION,gate=fast_gate.JOB,controller=brake.VERSION,info=meta,
                identity=identity(),training_sha=plan["training_sha"],models=list(ranker.MODEL_FILES),
                subset_fixed=reference,ppo_updates=0,test="sealed")
    save(dest/"protocol.json",policy)
    x,y=x.cuda(),y.cuda()
    details={}
    updates=0
    for recipe,fit in zip(RECIPES,(old.fit_fold,load_fold),strict=True):
        folder=dest/recipe
        folder.mkdir()
        details[recipe]={}
        for file,seed in zip(ranker.MODEL_FILES,ranker.SEEDS,strict=True):
            run.status(stage="fit_expanded_selector",recipe=recipe,seed=seed,rows=len(x),positive=meta["positive"])
            net,report,proof=ranker.fit_one(x,y,meta,seed,run.check,fit)
            updates+=report["supervised_updates"]
            run.status(supervised_updates=updates,calibration=report["out_of_fold"])
            path=folder/file
            weights(path,dict(version=VERSION,controller=brake.VERSION,seed=seed,recipe=recipe,
                    gate=fast_gate.JOB,training_sha=plan["training_sha"],features=NAMES,
                    model=net.state_dict(),identity=identity()))
            traces=folder/(file+".folds")
            weights(traces,proof)
            loaded,_=restore(path,"cpu")
            with torch.no_grad():
                torch.testing.assert_close(loaded.rank(table["x"]),net.rank(table["x"]),rtol=0,atol=0)
            subset=ranker.quality(proof["scores"][start:],proof["targets"][start:],
                                  report["out_of_fold"]["threshold"])
            details[recipe][file]=dict(**report,sha=sha(path),folds_sha=sha(traces),new_subset_oof=subset)
            save(folder/(file+".json"),details[recipe][file])
    selected=choose(details)
    save(dest/"fit.json",dict(**policy,selected=selected,results_by_recipe=details,supervised_updates=updates))
    inspect(run.root)
    return "expanded_fit_selected" if selected else "expanded_fit_declined"


if __name__=="__main__":
    root,=sys.argv[1:]
    Run(root,"fit06",1200).execute(train)
