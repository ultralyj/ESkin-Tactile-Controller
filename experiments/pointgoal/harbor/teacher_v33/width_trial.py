"""3.3.11-P8. Paired, student-only width diagnostic. No optimization on these states."""
import gc
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

from harbor.pointgoal import core
from harbor.pointgoal.student import validate_inputs
from . import grasp_width as w, phase_hold as h, audit_phase_hold as p7, width_proof as proof
from .evidence import read,save
from .learn import load
from .night import Run


JOB = "bc09"
FILES = list(dict.fromkeys(h.FILES+["grasp_width.py","width_trial.py","width_proof.py","audit_phase_hold.py"]))


def prepare(root):
    prior = root/h.JOB
    stored = read(prior/"result.json")
    checks = read(root/(h.JOB+"-recheck.json"))
    keys = {str(k) for k in h.p6.bc.SEEDS}
    plan = stored["plan"]
    if (read(root/(h.JOB+"-end.json"))["result"]!="student_hold_recorded"
            or plan!=read(prior/"protocol.json") or checks["summary_sha"]!=core.sha(prior/"result.json")
            or checks["code"]!=core.sha(Path(p7.__file__)) or stored["test"]!="sealed"
            or plan["dev"]!=h.DEV or plan["version"]!=h.VERSION or plan["keys"]!=list(h.KEYS)
            or set(stored["results"])!=keys or set(checks["results"])!=keys
            or any(v!=core.sha(Path(__file__).with_name(k)) for k,v in plan["code"].items())):
        raise ValueError("Incompatible P7 reference")
    for seed,r in stored["results"].items():
        if (any(x["any_new"]["tipped"] for x in r["effects"].values()) or
                checks["results"][seed]["source"]!=r["sha"] or
                core.sha(prior/seed/"result.json")!=r["sha"]):
            raise ValueError("Unsafe origin or missing P7 evidence")
    geometry = w.geometry(root)
    if (read(root/w.CHECK)!=geometry or not geometry["passed"]
            or geometry["profiles"]!=plan["protocol"]["profiles"]["profiles"]):
        raise ValueError("Span change did not pass before use")
    spec = dict(version=w.VERSION,role="known_cases_diagnostic",test="sealed",modes=list(w.MODES),
        change_m=list(w.WIDTH_M),ticks=w.DURATION,limit_rad=w.LIMIT_RAD,lower_m=w.HEIGHT_M,
        prior=checks["summary_sha"],calibration=core.sha(root/w.CHECK),base_dev=h.DEV,
        code={k:core.sha(Path(__file__).with_name(k)) for k in FILES if k.endswith(".py")})
    table = load(root/w.pp.CACHE/"profiles.pt")["grasp"][-1]
    return spec,plan["protocol"],table


class Width:
    """Use the saved trigger measurement and only current point and proprioceptive inputs."""
    def __init__(self, lane, x, coef, home, limits, rates):
        self.lane = lane
        self.offset = w.difference(x,coef,w.WIDTH_M[lane])
        self.home = home
        self.limits = limits
        self.rates = rates
        self.i = 0

    def __call__(self, obs):
        validate_inputs(obs)
        previous = obs["proprio"][:,-14:-2]
        if not self.i:
            self.active = w.engage(obs["cloud"]) & (self.lane>=2)
            self.start = w.phase.targets.radians(previous,self.home,self.limits)
        q = w.command(self.i,previous,self.start,self.offset,self.active,self.home,self.limits,self.rates)
        self.i += 1
        return torch.cat((q,torch.zeros_like(q[:,:2])),1)


def common(root,seed):
    path = root/h.JOB/str(seed)
    r = read(path/"result.json")
    start = read(path/"timing.json")
    if (r["plan"]["state"]!=core.sha(path/"state.pt")
            or r["plan"]["ground"]!=core.sha(path/"ground.npz")
            or r["fork_sha"]!=core.sha(path/"fork.npz")
            or start["sensor_sha"]!=core.sha(path/"ground.sensor.pt")
            or start["first"]!=r["arms"]["park"]["ticks"]["trigger"]):
        raise ValueError("Invalid original student input")
    state = load(path/"state.pt")
    x = proof.measured(path,state)
    with np.load(path/"ground.npz") as z:
        p7.geometry(z,state)
    return path,state,x


def simulate(run,seed,static,table):
    path,state,x = common(run.root,seed)
    src = state["source"]
    lane = h.branches.lane_plan(len(src),len(w.MODES))
    run.status(stage="width_replay",seed=seed,lanes=len(lane),sources=len(src))
    with h.reserve():
        env,_ = core.build("student",len(lane),h.p6.bc.SEEDS[0],train=False)
    device = env.device
    rates = env.p.rates[0].clone()
    if (not torch.equal(rates.cpu(),torch.tensor(static["rates"]))
            or not torch.equal(env.ready.cpu(),torch.tensor(static["home"]))
            or not torch.equal(env.p.limits.cpu(),torch.tensor(static["limits"]))):
        raise ValueError("Unexpected actuator calibration")
    idx = env.ids.new_tensor(lane)
    cols = src.to(device)[idx]
    ages = state["age"].to(device)[idx]
    bank = h.branches.SensorBank(env,SimpleNamespace(env=env))
    h.branches.confirm_inputs(env,bank,state,idx,ages)
    policies = [Width(i,x.to(device),table.to(device),env.ready,env.p.limits,rates) for i in range(4)]
    suffix,error = h.branches.simulate(run,env,state["noise"].to(device),cols,ages,policies)
    arr = h.join(path,state,suffix,cols.cpu().numpy(),ages.cpu().numpy())
    run.check()
    dest = run.root/run.name/str(seed)
    dest.mkdir()
    np.savez_compressed(dest/"fork.npz",**arr)
    report = proof.review(path,state,arr,x,table,static)
    if error>1.e-6:
        raise ValueError("Different protected command")
    return dict(**report,seed=seed,guard_error=error,source=core.sha(path/"result.json"),
                fork_sha=core.sha(dest/"fork.npz"))


@torch.inference_mode()
def study(run):
    root = run.root
    dest = root/run.name
    run.status(stage="width_validation")
    spec,static,table = prepare(root)
    run.check()
    dest.mkdir()
    run.archive(FILES)
    save(dest/"protocol.json",spec)
    report = dict(plan=spec,test="sealed",results={},supervised_updates=0,student_updates=0,ppo_updates=0)
    for seed in h.p6.bc.SEEDS:
        data = simulate(run,seed,static,table)
        file = dest/str(seed)/"result.json"
        save(file,data)
        report["results"][str(seed)] = dict(sha=core.sha(file),
                 totals={k:v["counts"]["all"] for k,v in data["arms"].items()},effects=data["effects"])
        save(dest/"result.json",report)
        if any(e["any_new"]["tipped"] for e in data["effects"].values()):
            return "width_new_tip"
        gc.collect()
        torch.cuda.empty_cache()
        run.check()
    return "student_width_diagnostic"


def check(root):
    path = root/JOB
    end = read(root/(JOB+"-end.json"))
    stored = read(path/"result.json")
    spec,static,table = prepare(root)
    dest = root/(JOB+"-recheck.json")
    if (dest.exists() or end["stage"]!="finished" or stored["plan"]!=spec or spec!=read(path/"protocol.json")
            or not stored["results"] or stored["test"]!="sealed"):
        raise ValueError("Unregistered, repeated or unfinished width diagnostic")
    verified = {}
    for seed,result in stored["results"].items():
        anchor,state,x = common(root,int(seed))
        file = path/seed/"result.json"
        rep = read(file)
        if (rep["source"]!=core.sha(anchor/"result.json") or result["sha"]!=core.sha(file)
                or rep["fork_sha"]!=core.sha(path/seed/"fork.npz") or rep["guard_error"]>1e-6):
            raise ValueError("Invalid action history")
        with np.load(path/seed/"fork.npz") as z:
            view = {k:z[k] for k in z.files}
        check = proof.review(anchor,state,view,x,table,static)
        if (any(rep[k]!=v for k,v in check.items()) or result["effects"]!=check["effects"]
                or result["totals"]!={k:v["counts"]["all"] for k,v in check["arms"].items()}):
            raise ValueError("Failed to reproduce controller effects")
        verified[seed] = result["sha"]
        print(seed,len(x),check["protected"])
    save(dest,dict(version=w.VERSION,test="sealed",check=verified,summary=core.sha(path/"result.json")))


if __name__=="__main__":
    torch.set_num_threads(2)
    if sys.argv[2:]==["check"]:
        check(Path(sys.argv[1]))
    elif sys.argv[2:]==["preflight"]:
        root = Path(sys.argv[1])
        plan,static,table = prepare(root)
        for seed in h.p6.bc.SEEDS:
            path,state,x = common(root,seed)
            print(seed,len(x),int(w.engage(state["snapshot"]["obs.cloud"]).sum()))
    elif len(sys.argv)==2:
        Run(sys.argv[1],JOB,1200).execute(study)
    else:
        raise ValueError("Unexpected arguments")
