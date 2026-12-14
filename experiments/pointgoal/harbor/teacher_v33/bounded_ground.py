"""3.3.4-R1. Full 50 Hz from-ground verification with no lookahead."""
from copy import deepcopy
import sys
from unittest.mock import patch

import torch

from . import brake, review
from .bounded_rank import FILES, models, restore
from .capacity import reserve
from .evidence import read, save
from .night import Run
from .rank_ground import physical_wins, PANELS
from .ranker import MODEL_FILES
from .turn import Window


class Direct(review.ClosedLoop):
    """Labels and scoring handles are unavailable to the action selector."""
    def __init__(self,env,actor,path,check):
        self.c = brake.Braked(env,actor)
        self.steps = 0
        self.check = check
        self.net = self.model_seed = None
        self.region = False
        if path is not None:
            if path.suffix == ".json":
                if read(path) != dict(version=brake.VERSION, controller="region"):
                    raise ValueError("Unexpected ground candidate")
                self.region = True
            else:
                self.net,self.model_seed = restore(path,env.device)
        self.bad = torch.zeros_like(env.ids,dtype=torch.bool)
        self.window = Window(env.ids)

    def __call__(self,obs):
        if self.steps%25 == 0:
            self.check()
        c = self.c
        c.features(obs)
        def decide(x):
            self.bad |= ~torch.isfinite(x).all(1)
            allowed = brake.permitted(x)
            if self.net is None:
                return torch.where(allowed,2,0) if self.region else torch.zeros_like(c.choice)
            scores = self.net.rank(x)
            chosen = scores[:,1] >= self.net.cut
            self.bad |= ~torch.isfinite(scores).all(1) | (chosen & ~allowed)
            return torch.where(chosen,2,0)
        return c.act(obs,self.window.act(c,obs,decide))

    def step(self,action):
        result = super().step(action)
        result[3]["replay_extra"]["ctrl"] = self.c.env.p.ctrl
        self.bad |= self.c.env.p.history_t.bool()
        return result


def attribute(comparison, disagreements):
    observed = set(comparison["gained"])
    comparison["disputed"] = sorted(observed & set(disagreements))
    comparison["raw_gained"] = sorted(observed)
    comparison["gained"] = sorted(observed-set(disagreements))
    comparison["net"] = len(comparison["gained"])-len(comparison["lost"])
    comparison["eligible"] &= comparison["net"] >= 3


def ground(run,model_job,check_job):
    fitted = run.root/model_job
    held = read(run.root/check_job/"result.json")
    if held["version"] != brake.VERSION or held["model_job"] != model_job:
        raise ValueError("Missing independent policy result")
    _, fit = models(fitted,"cpu")
    dest = run.root/run.name
    dest.mkdir()
    run.archive(FILES+["bounded_ground.py","rank_ground.py","review.py","bounded_check.py"])
    seed, holds = PANELS[run.name]
    if len({seed,*holds}) != 4 or {seed,*holds} & set(fit["info"]["pools"]):
        raise ValueError("Development overlap")
    policies = dict(zip(("first","second"),(fitted/name for name in MODEL_FILES),strict=True))
    region = dest/"region.json"
    save(region,dict(version=brake.VERSION,controller="region"))
    def evaluate(tag,scene_seed,candidates):
        folder = dest/tag
        run.status(stage="ground", panel=tag, seed=scene_seed, p2_passed=held["passed"])
        with reserve(), patch.object(review,"ClosedLoop",Direct), patch.object(review,"_audit",brake.audit):
            rows = review._batch(folder,scene_seed,candidates,run.check)
        rows = physical_wins(folder,rows)
        disagreement = {f["case"] for f,r in zip(read(folder/"F.json"),read(folder/"Frepeat.json"),
                        strict=True) if f["success"] != r["success"] or f["clean_carry"] != r["clean_carry"]}
        for k,v in rows.items():
            proof = brake.proof(folder/f"{k}.npz")
            save(folder/f"{k}-brake.json",proof)
            v["braked"] = [j for j, item in enumerate(proof) if item]
            if k != "F":
                c = v["comparison"]
                c["brake_in_gain"] = sorted(set(c["gained"]) & set(v["braked"]))
                c["eligible"] &= not c["brake_in_gain"]
                if k != "Frepeat":
                    attribute(c,disagreement)
        save(folder/"ground.json",rows)
        return rows
    dev = evaluate("dev",seed,{**policies,"region":region})
    primary = held["passed"] and all(dev[tag]["comparison"]["eligible"] for tag in policies)
    report = dict(version=brake.VERSION,model_job=model_job,check_job=check_job,p2_passed=held["passed"],
                  dev=dev,eligible=primary,status="diagnostic_only",test="sealed")
    save(dest/"result.json",report)
    if primary:
        panels = [evaluate("hold"+str(i),s,policies) for i,s in enumerate(holds,1)]
        robust = deepcopy(panels)
        for group in robust:
            for tag in policies:
                c = group[tag]["comparison"]
                group[tag]["changed_cases"] = sorted(set(group[tag]["changed_cases"])-set(c["disputed"]))
        verdict = review._paired(robust)
        if any(p[t]["comparison"][k] for p in panels for t in policies for k in (
                "lost_hits","no_evidence","brake_in_gain")):
            verdict["status"] = "failed"
        report.update(held=panels,paired=verdict,status=verdict["status"])
        save(dest/"result.json",report)
    return report["status"]


if __name__ == "__main__":
    root,job,model_job,check_job = sys.argv[1:]
    Run(root,job,6600).execute(ground,model_job,check_job)
