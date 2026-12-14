"""3.3.6-L1. Prospective evaluation wrappers. The older gates remain immutable."""
from pathlib import Path
import sys
from unittest.mock import patch

import torch

from harbor.pointgoal.core import sha
from . import bounded_check, bounded_ground, bounded_rank, fit_more, fork_air, ranker
from .evidence import read
from .night import Run


SOURCES={"learn01":4537101,"learn02":4537201,"learn03":4537301}
KEYS=("region","opposite","old1","old2","base1","base2","load1","load2")
FILES=fit_more.FILES+["more_check.py"]
original_decide=fork_air.decide


def compare(x,nets):
    if len(nets)!=6:
        raise ValueError("Matched comparisons require three pairs")
    blocks=[original_decide(x,nets[i:i+2]) for i in (0,2,4)]
    if not all(torch.equal(blocks[0][:,:2],b[:,:2]) for b in blocks[1:]):
        raise ValueError("The two deterministic controls changed")
    return torch.cat([blocks[0],blocks[1][:,2:],blocks[2][:,2:]],1)


def expanded(path,device):
    nets,report=fit_more.models(path.parent,device)
    if path.name!=report["selected"]:
        raise ValueError("Not the preregistered winner")
    return nets,report


def comparison_models(path,device):
    _,report=expanded(path,device)
    old,earlier=bounded_rank.models(path.parent.parent/"fit04",device)
    nets=list(old)
    results={"old"+str(j):earlier["results"][name]
             for j,name in enumerate(ranker.MODEL_FILES,1)}
    for recipe in fit_more.RECIPES:
        for j,name in enumerate(ranker.MODEL_FILES,1):
            model,_=fit_more.restore(path.parent/recipe/name,device)
            nets.append(model)
            results[recipe+str(j)]=report["results_by_recipe"][recipe][name]
    if tuple(results)!=KEYS[2:]:
        raise ValueError("Bad order for frozen predictions")
    return nets,{**report,"results":results}


def authorize(root,gate):
    # The expanded fitting table, including its original rows and all response
    # hashes, is checked again in expanded() before these weights are used.
    if (gate!=fit_more.fast_gate.JOB
            or read(root/(gate+"-end.json")).get("result")!="turn_action_verified"
            or read(root/"fit06-end.json").get("result")!="expanded_fit_selected"):
        raise ValueError("Cannot evaluate an unverified fit")


def check(run):
    root=run.root
    source=read(root/"fit06"/"fit.json")
    authorize(root,source["gate"])
    recipe=source["selected"]
    if recipe not in fit_more.RECIPES:
        raise ValueError("No safe selector")
    model=f"fit06/{recipe}"
    if run.name=="check06":
        if read(root/"policy02-end.json").get("result")!="policy_sample_ready":
            raise ValueError("Need the fresh stratified panel")
        with patch.object(bounded_check,"models",expanded),patch.object(bounded_check,"FILES",FILES):
            return bounded_check.check(run,model,"policy02")
    direct=read(root/"check06"/"result.json")
    if (direct["model_job"]!=model or direct["pool"]!="policy02"
            or read(root/"check06-end.json")["stage"]!="finished"):
        raise ValueError("Direct check missing or inconsistent")
    if run.name=="ground02":
        with (patch.object(bounded_ground,"models",expanded),patch.object(bounded_ground,"FILES",FILES),
              patch.object(bounded_ground,"restore",fit_more.restore)):
            return bounded_ground.ground(run,model,"check06")
    if run.name not in SOURCES:
        raise ValueError("Unexpected prospective panel")
    for key in list(SOURCES)[:list(SOURCES).index(run.name)]:
        prior=read(root/"source"/key/"hashes.json")
        if any(prior[k]!=sha(Path(__file__).with_name(k)) for k in FILES if k.endswith(".py")):
            raise ValueError("Expanded evaluation protocol changed")
    with (patch.object(fork_air,"SOURCES",SOURCES),patch.object(fork_air,"KEYS",KEYS),
          patch.object(fork_air,"FILES",FILES),patch.object(fork_air,"VERSION",fit_more.VERSION),
          patch.object(fork_air,"decide",compare),patch.object(fork_air,"models",comparison_models),
          patch.object(fork_air,"authorized",authorize)):
        return fork_air.run_panel(run,model,"check06")


if __name__=="__main__":
    root,job=sys.argv[1:]
    Run(root,job,6600 if job=="ground02" else 3300).execute(check)
