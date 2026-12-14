"""P10. Keep wheels parked and test vertical forearm movement on archived P7 cases."""
import gc
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

from harbor.pointgoal import core
from harbor.pointgoal.student import validate_inputs
from . import rise_gate as gate, rise_proof as proof, phase_hold as h, width_trial as reuse
from .evidence import read,save
from .night import Run


JOB = "bc12"
FILES = list(dict.fromkeys(reuse.FILES+["transport_gate_points.py","rise_gate.py","rise_proof.py",
                                      "rise_trial.py","night_ledger.py","full_targets.py"]))


def plan(root):
    check = read(root/gate.CHECK)
    if not check["passed"] or check!=gate.validate(root):
        raise ValueError("Missing or failed kinematic gate")
    spec,static,_ = reuse.prepare(root)
    crossing = read(root/"bc11-recheck.json")
    evidence = read(root/"bc11"/"result.json")
    if (read(root/"bc11-end.json").get("result")!="paired_motion_checked"
            or crossing["summary"]!=core.sha(root/"bc11"/"result.json")
            or evidence["test"]!="sealed" or evidence["plan"]["state"]!=spec["prior"]
            or any(v["added"]["tipped"] for r in evidence["results"].values() for v in r["effects"].values())):
        raise ValueError("Unresolved prior incident")
    return dict(version=gate.VERSION,test="sealed",role="known_cases_only",source=spec["prior"],
                modes=list(gate.MODES),gate=core.sha(root/gate.CHECK),
                p9=crossing["summary"],ticks=gate.TICKS,metres=gate.MAX_M,
                code={k:core.sha(Path(__file__).with_name(k)) for k in FILES if k.endswith(".py")}),static


class Lift:
    def __init__(self, sequence):
        self.sequence = sequence
        self.t = 0

    def __call__(self,obs):
        validate_inputs(obs)
        q = self.sequence[min(self.t,gate.TICKS-1)]
        self.t += 1
        return torch.cat((q,torch.zeros_like(q[:,:2])),1)


def simulate(run,seed,calibration):
    source,state,_ = reuse.common(run.root,seed)
    refs = proof.schedule(state,calibration)
    src = state["source"]
    layout = h.branches.lane_plan(len(src),len(gate.MODES))
    run.status(stage="rise_replay",seed=seed,sources=len(src),lanes=len(layout))
    with h.reserve():
        env,_ = core.build("student",len(layout),h.p6.bc.SEEDS[0],train=False)
    device = env.device
    if (not torch.equal(env.ready.cpu(),torch.tensor(calibration["home"]))
            or not torch.equal(env.p.rates[0].cpu(),torch.tensor(calibration["rates"]))
            or not torch.equal(env.p.limits.cpu(),torch.tensor(calibration["limits"]))):
        raise ValueError("Unexpected actuator calibration")
    index = env.ids.new_tensor(layout)
    columns,clocks = src.to(device)[index],state["age"].to(device)[index]
    bank = h.branches.SensorBank(env,SimpleNamespace(env=env))
    h.branches.confirm_inputs(env,bank,state,index,clocks)
    policies = [Lift(refs[name]["target"].to(device)) for name in gate.MODES]
    raw,error = h.branches.simulate(run,env,state["noise"].to(device),columns,clocks,policies)
    if not np.isfinite(error) or error>1.e-6:
        raise ValueError("Student command differs after protection")
    data = h.join(source,state,raw,columns.cpu().numpy(),clocks.cpu().numpy())
    run.check()
    dest = run.root/run.name/str(seed)
    dest.mkdir()
    np.savez_compressed(dest/"fork.npz",**data)
    scores = proof.review(source,state,data,calibration)
    return dict(**scores,seed=seed,guard=error,origin=core.sha(source/"result.json"),
            fork_sha=core.sha(dest/"fork.npz"))


@torch.inference_mode()
def study(run):
    run.status(stage="validate_rise")
    spec,static = plan(run.root)
    dest = run.root/run.name
    dest.mkdir()
    run.archive(FILES)
    save(dest/"protocol.json",spec)
    report = dict(plan=spec,test="sealed",results={},supervised_updates=0,student_updates=0,ppo_updates=0)
    for seed in h.p6.bc.SEEDS:
        run.check()
        data = simulate(run,seed,static)
        file = dest/str(seed)/"result.json"
        save(file,data)
        report["results"][str(seed)] = dict(sha=core.sha(file),effects=data["effects"],
                totals={k:v["counts"] for k,v in data["arms"].items()})
        save(dest/"result.json",report)
        if any(a["any_new"]["tipped"] for a in data["effects"].values()):
            return "rise_new_tip"
        gc.collect()
        torch.cuda.empty_cache()
    return "rise_diagnostic"


@torch.inference_mode()
def check(root):
    end = read(root/(JOB+"-end.json"))
    dest = root/(JOB+"-recheck.json")
    folder = root/JOB
    spec,static = plan(root)
    report = read(folder/"result.json")
    complete = end.get("result")=="rise_diagnostic"
    if (dest.exists() or end["stage"]!="finished" or spec!=read(folder/"protocol.json")
            or spec!=report["plan"] or end["supervised_updates"] or end["ppo_updates"]
            or (not complete and end.get("result")!="rise_new_tip")
            or (complete and list(report["results"])!=[str(k) for k in h.p6.bc.SEEDS])):
        raise ValueError("Unregistered or repeated verification")
    verified = {}
    for seed,item in report["results"].items():
        path,state,_ = reuse.common(root,int(seed))
        p = folder/seed
        doc = read(p/"result.json")
        if (doc["origin"]!=core.sha(path/"result.json") or doc["guard"]>1.e-6
                or doc["fork_sha"]!=core.sha(p/"fork.npz") or item["sha"]!=core.sha(p/"result.json")):
            raise ValueError("Changed candidate trace")
        with np.load(p/"fork.npz") as z:
            data = {k:z[k] for k in z.files}
        test = proof.review(path,state,data,static)
        if (any(doc[k]!=v for k,v in test.items()) or item["effects"]!=test["effects"]
                or item["totals"]!={k:v["counts"] for k,v in test["arms"].items()}):
            raise ValueError("Inconsistent motion or outcome")
        verified[seed] = item["sha"]
        print(seed,test["checks"])
    advance = [k for k in gate.MODES[2:] if complete and
               all(o["effects"][k]["advance"] for o in report["results"].values())]
    save(dest,dict(version=gate.VERSION,test="sealed",check=verified,summary=core.sha(folder/"result.json"),
            eligible_for_later_review=advance))


if __name__=="__main__":
    torch.set_num_threads(2)
    if len(sys.argv)==3 and sys.argv[2]=="check":
        check(Path(sys.argv[1]))
    elif len(sys.argv)==2:
        Run(sys.argv[1],JOB,950).execute(study)
    else:
        raise ValueError("Expected ROOT [check]")
