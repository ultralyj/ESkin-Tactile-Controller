"""3.3.10-L2. Independent matched turn study. No rollout is used for fitting."""
from pathlib import Path
from unittest.mock import patch
import sys

import torch

from harbor.pointgoal.core import sha
from . import audit_air, bounded_rank, fit_aux, fit_more, fork_air, more_check, ranker
from .evidence import arm_indices, read, save
from .night import Run


SOURCES = {"aux01":4538101, "aux02":4538201}
KEYS = ("region","opposite","old1","old2","base1","base2","aux1","aux2")
FILES = list(dict.fromkeys(fit_aux.FILES+["aux_check.py","more_check.py","audit_air.py"]))


def models(root, device):
    if read(root/"fit10-end.json").get("result")!="aux_candidate":
        raise ValueError("No qualifying auxiliary study")
    old, earlier = bounded_rank.models(root/"fit04",device)
    base, original = fit_more.models(root/"fit06",device)
    extra = fit_aux.inspect(root)
    mode = extra["selected"]
    if (mode not in fit_aux.ARMS or original["selected"]!="base" or original["info"]!=extra["info"]
            or original["gate"]!=extra["gate"] or read(root/"check06"/"result.json")["passed"]):
        raise ValueError("Missing prerequisites")
    nets = list(old)+list(base)+[fit_aux.restore(root/"fit10"/mode/f,device)[0] for f in ranker.MODEL_FILES]
    stats = {}
    for name,doc in (("old",earlier["results"]),("base",original["results"]),
                     ("aux",extra["results_by_recipe"][mode])):
        for i,f in enumerate(ranker.MODEL_FILES,1):
            stats[name+str(i)] = doc[f]
    if tuple(stats)!=KEYS[2:]:
        raise ValueError("Comparison order changed")
    info = dict(model="fit10/"+mode,reference="fit06/base",previous="fit04",
                weights={k:v["sha"] for k,v in stats.items()},version=fit_aux.VERSION,dev=SOURCES,
                test="sealed",status="diagnostic_only",protocol=sha(Path(__file__)))
    return nets,{**original,"results":stats},info


def study(run):
    root = run.root
    if run.name not in SOURCES:
        raise ValueError("Unregistered source")
    run.status(stage="audit_auxiliary_weight_hashes")
    nets, report, info = models(root,"cuda")
    for item in list(SOURCES)[:list(SOURCES).index(run.name)]:
        if (read(root/(item+"-control.json"))!=info or
                read(root/(item+"-end.json")).get("result")!="paired_forks_recorded"):
            raise ValueError("Earlier panel or controller does not match")
    save(root/(run.name+"-control.json"),info)
    def group(path,device):
        if path!=root/"fit06"/"base" or device!="cuda":
            raise ValueError("Base not matched to the direct assessment")
        return nets,report
    # The designated first-load comparison is the failed fit06/base study.
    # fit10 participates only in this independent, no-promotion diagnostic.
    with (patch.object(fork_air,"SOURCES",SOURCES), patch.object(fork_air,"KEYS",KEYS),
          patch.object(fork_air,"FILES",FILES), patch.object(fork_air,"VERSION",fit_aux.VERSION),
          patch.object(fork_air,"models",group), patch.object(fork_air,"decide",more_check.compare),
          patch.object(fork_air,"authorized",more_check.authorize)):
        return fork_air.run_panel(run,info["reference"],"check06")


def audit(root,names):
    if not names or list(SOURCES)[:len(names)]!=names:
        raise ValueError("Invalid order or skipped panel")
    file = root/("compare10-"+str(len(names))+".json")
    if file.exists():
        raise ValueError("A report is already recorded")
    nets,report,info = models(root,"cpu")
    values = [x["sha"] for x in report["results"].values()]
    for name in names:
        if read(root/(name+"-control.json"))!=info or read(root/(name+"-end.json"))["stage"]!="finished":
            raise ValueError("Incomplete recording")
    joints = arm_indices()
    with patch.object(more_check,"SOURCES",SOURCES),patch.object(more_check,"KEYS",KEYS):
        records = [audit_air.verify(root,name,nets,values,joints,True) for name in names]
    summary = audit_air.aggregate(records)
    save(file,dict(version=fit_aux.VERSION,controls=info,summary=summary,records=records,test="sealed"))
    print(summary["n"],{k:(v["clean_carry"],v["gain"],v["any_hit_loss"],v["any_new_events"])
                     for k,v in summary["arms"].items()})


if __name__=="__main__":
    torch.set_num_threads(2)
    root,job,*jobs = sys.argv[1:]
    if job=="audit":
        audit(Path(root),jobs)
    elif not jobs and job in SOURCES:
        Run(root,job,1600).execute(study)
    else:
        raise ValueError("Unexpected panel")
