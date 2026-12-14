"""3.3.12-P9.2. Diagnose point-guided travel on archived student grasps only."""
import gc
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

from harbor.pointgoal import core
from harbor.pointgoal.student import validate_inputs
from . import phase_hold as h, width_trial as reuse, transport_trial_points as trial
from . import transport_pair as proof
from .evidence import read, save
from .learn import load, save as weights
from .night import Run


JOB = "bc11"
VERSION = "3.3.12-P9.2"
FILES = list(dict.fromkeys(reuse.FILES+trial.FILES+[
    "transport_credit.py", "transport_fork.py", "transport_pair.py",
]))


def plan(root):
    origin = root/trial.JOB
    result = read(origin/"result.json")
    verified = read(root/(trial.JOB+"-recheck.json"))
    if (read(root/(trial.JOB+"-end.json")).get("result")!="student_transport_diagnostic"
            or result["new_tips"] or result["test"]!="sealed"
            or result["plan"]!=read(origin/"protocol.json")
            or result["plan"]["teacher_motion"]!=core.sha(root/trial.fit.JOB/"result.json")
            or verified["source"]!=core.sha(origin/"result.json")
            or set(verified["results"])!=set(result["ground"])
            or any(v!=core.sha(Path(__file__).with_name(k)) for k,v in result["plan"]["code"].items())):
        raise ValueError("Incomplete or changed ground study")
    if (len(result["ground"])!=6 or len(result["paired"])!=4
            or any(verified["results"][k]["credit"]["matched"] for k in result["paired"])):
        raise ValueError("This investigation requires the earlier unmatched panel")
    prior,static,_ = reuse.prepare(root)
    if prior["base_dev"]==result["plan"]["dev"]:
        raise ValueError("Expected a separate archived development pool")
    models = trial.authorize(root)
    if tuple(models["admitted"])!=proof.MODES[2:]:
        raise ValueError("Missing frozen transport models")
    spec = dict(version=VERSION, test="sealed", role="known_cases_only", models=models["admitted"],
                previous=verified["source"], state=prior["prior"], source_dev=prior["base_dev"],
                switch=proof.WAIT, lanes=list(proof.MODES), limits=list(trial.LIMITS), height=trial.HEIGHT,
                code={k:core.sha(Path(__file__).with_name(k)) for k in FILES if k.endswith(".py")})
    return spec, static, models


class Drive:
    def __init__(self, policy, limits):
        self.policy = policy
        self.limits = limits
        self.t = 0
        self.active = None
        self.history = []
        self.commands = []

    def __call__(self, obs):
        validate_inputs(obs)
        previous = obs["proprio"][:, -14:]
        cloud = obs["cloud"]
        if self.t <= proof.WAIT:
            self.history.append(torch.cat([obs[k].flatten(1) for k in proof.SENSORS], 1))
        floor = cloud[:,:,:,2].amin(2)+.25
        high = (floor>trial.HEIGHT).all(1)
        if self.t == proof.WAIT and self.policy is not None:
            self.active = high
        elif self.active is not None:
            self.active = self.active & high
        else:
            self.active = torch.zeros_like(high)
        x = trial.fit.inputs(cloud) if self.policy is not None else cloud.new_zeros((len(cloud),trial.fit.DIM))
        desire = self.policy(x) if self.policy is not None else torch.zeros_like(floor)
        velocity = trial.velocity(previous[:,12:], desire, self.active, self.limits)
        output = torch.cat((previous[:,:12], velocity), 1)
        applied = h.branches.limit_student_action(output.clamp(-1,1),cloud)
        self.commands.append(torch.cat((floor,self.active[:,None],desire,velocity,applied[:,12:],x),1))
        self.t += 1
        return output


def execute(run, seed, static, models):
    path,state,_ = reuse.common(run.root,seed)
    src = state["source"]
    lanes = h.branches.lane_plan(len(src),len(proof.MODES))
    run.status(stage="point_transport_fork",seed=seed,sources=len(src),lanes=len(lanes))
    with h.reserve():
        env,_ = core.build("student",len(lanes),h.p6.bc.SEEDS[0],train=False)
    device = env.device
    if (not torch.equal(env.ready.cpu(),torch.tensor(static["home"]))
            or not torch.equal(env.p.rates[0].cpu(),torch.tensor(static["rates"]))
            or not torch.equal(env.p.limits.cpu(),torch.tensor(static["limits"]))):
        raise ValueError("Actuator calibration changed")
    index = env.ids.new_tensor(lanes)
    ids = src.to(device)[index]
    age = state["age"].to(device)[index]
    bank = h.branches.SensorBank(env,SimpleNamespace(env=env))
    h.branches.confirm_inputs(env,bank,state,index,age)
    rates = env.ready.new_tensor(trial.LIMITS)
    policies = [Drive(None if i<2 else trial.restore(run.root,k,models,device),rates)
                for i,k in enumerate(proof.MODES)]
    suffix,err = h.branches.simulate(run,env,state["noise"].to(device),ids,age,policies)
    if not np.isfinite(err) or err>1.e-6:
        raise ValueError("Unverified point safety limit")
    view = h.join(path,state,suffix,ids.cpu().numpy(),age.cpu().numpy())
    trace = {field:torch.stack([torch.stack(getattr(a,field)) for a in policies],2).cpu()
             for field in ("history","commands")}
    run.check()
    dest = run.root/run.name/str(seed)
    dest.mkdir()
    np.savez_compressed(dest/"fork.npz",**view)
    weights(dest/"input.pt",trace)
    results = proof.review(path,state,view,trace,run.root,models)
    return dict(**results,seed=seed,control_error=err,source=core.sha(path/"result.json"),
                sha=core.sha(dest/"fork.npz"),record=core.sha(dest/"input.pt"))


@torch.inference_mode()
def study(run):
    run.status(stage="pair_point_motion")
    spec,static,models = plan(run.root)
    dest = run.root/run.name
    dest.mkdir()
    run.archive(FILES)
    save(dest/"protocol.json",spec)
    report = dict(plan=spec,test="sealed",results={},supervised_updates=0,student_updates=0,ppo_updates=0)
    for seed in h.p6.bc.SEEDS:
        run.check()
        item = execute(run,seed,static,models)
        file = dest/str(seed)/"result.json"
        save(file,item)
        report["results"][str(seed)] = dict(sha=core.sha(file),effects=item["effects"],counts=item["counts"])
        save(dest/"result.json",report)
        if any(v["added"]["tipped"] for v in item["effects"].values()):
            return "paired_motion_new_tip"
        gc.collect()
        torch.cuda.empty_cache()
    return "paired_motion_checked"


@torch.inference_mode()
def audit(root):
    old = root/JOB
    end = read(root/(JOB+"-end.json"))
    report = read(old/"result.json")
    spec,_,models = plan(root)
    output = root/(JOB+"-recheck.json")
    completed = end.get("result")=="paired_motion_checked"
    if (output.exists() or end["stage"]!="finished" or spec!=read(old/"protocol.json")
            or spec!=report["plan"] or end["supervised_updates"] or end["ppo_updates"]
            or (not completed and end.get("result")!="paired_motion_new_tip")
            or (completed and list(report["results"])!=[str(k) for k in h.p6.bc.SEEDS])):
        raise ValueError("Missing or changed trial")
    verified = {}
    for seed,item in report["results"].items():
        path,state,_ = reuse.common(root,int(seed))
        folder = old/seed
        doc = read(folder/"result.json")
        if (item["sha"]!=core.sha(folder/"result.json") or doc["source"]!=core.sha(path/"result.json")
                or doc["sha"]!=core.sha(folder/"fork.npz") or doc["record"]!=core.sha(folder/"input.pt")
                or doc["control_error"]>1.e-6):
            raise ValueError("Evidence changed")
        with np.load(folder/"fork.npz") as z:
            data = {k:z[k] for k in z.files}
        rows = proof.review(path,state,data,load(folder/"input.pt"),root,models)
        if (any(doc[k]!=v for k,v in rows.items()) or rows["effects"]!=item["effects"]
                or rows["counts"]!=item["counts"]):
            raise ValueError("Mismatched metrics")
        verified[seed] = item["sha"]
        print(seed,rows["checks"])
    save(output,dict(version=VERSION,test="sealed",check=verified,summary=core.sha(old/"result.json")))


if __name__=="__main__":
    torch.set_num_threads(2)
    if len(sys.argv)==3 and sys.argv[2]=="check":
        audit(Path(sys.argv[1]))
    elif len(sys.argv)==2:
        Run(sys.argv[1],JOB,950).execute(study)
    else:
        raise ValueError("Expected ROOT [check]")
