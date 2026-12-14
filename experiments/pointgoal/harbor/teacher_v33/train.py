"""3.3.0. Isolated training entry, conditional on repeated independent action checks."""
from pathlib import Path
import sys
import time
from .evidence import read, save, judge, MIN_TRAIN, MIN_VALID, NEW_STREAMS
from .night import Run, DEADLINE, VERSION

DEV = 3361213
HOLDS = (3371213,3381213,3391213)


def check_gate(root):
    from harbor.pointgoal.core import sha
    gate = read(root/"gate.json")
    if not gate["passed"] or gate["version"]!=VERSION or not gate["physical"]:
        raise ValueError("Action verification did not pass")
    if gate["blocked"]!=read(root/"blocked.json"):
        raise ValueError("Action permissions changed")
    frozen = read(root/"confirmation"/"frozen.json")
    if tuple(frozen["streams"])!=NEW_STREAMS:
        raise ValueError("Continuation streams changed")
    score = judge(frozen["picks"], [read(root/"confirmation"/f"scored-{r}.json") for r in range(2)])
    if not score["passed"] or len(score["gains"])<MIN_VALID or score!=gate["confirmation"]:
        raise ValueError("Unverified hold-out improvement")
    seeds = {gate["independent_seed"]}
    total = 0
    for folder in sorted(p.parent for p in root.glob("batch[0-9]*/search.json")):
        spec = read(folder/"spec.json")
        if spec["seed"] in seeds or spec["policy"]!=sha(Path(__file__).with_name("policy.py")):
            raise ValueError("Overlap with action hold-out or changed policy")
        seeds.add(spec["seed"])
        report = read(root/(folder.name+"-responses.json"))
        sources = sorted({r["source"] for r in read(folder/"pairs.json")
                          if r["stage"]!="stable" and set(r["positives"])-set(gate["blocked"])})
        if not report["physical"] or sources!=report["verified"] or report["seed"]!=spec["seed"]:
            raise ValueError("Unsupported positive label")
        total+=len(sources)
    if total<MIN_TRAIN or total!=gate["training_unique"]:
        raise ValueError("Too few different training scenarios")
    return total


def train(run):
    from . import learn,review
    root = run.root
    total = check_gate(root)
    run.archive(["train.py","night.py","panel.py","evidence.py","policy.py","review.py","learn.py","PLAN.md"])
    save(root/"training-spec.json",dict(version=VERSION,dev=DEV,holds=HOLDS,seed=learn.SEED,
                                       independent=review.SECOND,labels=total))
    run.status(stage="P2_supervised", verified_train=total)
    def screen(path):
        run.status(stage="P2_ground", supervised_updates=read(root/"P2"/"fit.json")["updates"])
        passed = review.screen(root,path,DEV,run.check)
        if not passed:
            run.status(stage="P3_ppo")
        return passed
    result = learn.run(root,run.check,screen)
    save(root/"learning.json",result)
    run.status(supervised_updates=result["supervised_updates"], ppo_updates=result["updates"],
               ppo_gradient_updates=result["ppo_gradient_updates"], learning=result["status"])
    if not result["eligible"]:
        return "P2_gate_failed"
    run.status(stage="P4",limit=min(time.time()+9000,DEADLINE))
    return review.confirm(root,result,DEV,HOLDS,run.check)


if __name__=="__main__":
    Run(sys.argv[1],"training",4*3600).execute(train)
