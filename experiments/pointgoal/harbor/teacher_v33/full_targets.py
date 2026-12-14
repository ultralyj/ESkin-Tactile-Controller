"""3.3.6-P4. CPU replay check and exact velocity labels for fresh full episodes."""
from pathlib import Path
import sys

import numpy as np
import torch

from harbor.pointgoal.core import sha
from . import audit_air, bounded_points as bp, brake, fast_gate, fork_air
from . import more_points as collect, panel, servo_targets as targets
from .evidence import arm_indices, physical, read, save
from .learn import load


CHECKS = "full-audits"


def replay(path, spec, report):
    meta = read(path/"chosen.json")
    source = np.asarray(meta["source"],dtype=int)
    age = np.asarray(meta["age"],dtype=int)
    if (not len(source) or len(source)!=len(set(source)) or not set(source)<=set(spec["admitted"])
            or meta["source"]!=report["observed"] or len(age)!=len(source)):
        raise ValueError("Unexpected intervention group")
    original, base = audit_air.verify_replay(path,"original",np.arange(panel.N),np.zeros(panel.N,int))
    src, starts = np.repeat(source,3),np.repeat(age,3)
    matched, trials = audit_air.verify_replay(path,"matched",src,starts)
    with np.load(path/"ground.npz") as z:
        for k in ("qpos","ctrl","applied_action_50hz","delta"):
            chosen = z[k]
            for i,(j,t) in enumerate(zip(source,age,strict=True)):
                for lane in range(3*i,3*i+3):
                    if not np.array_equal(original[k][:t,j],matched[k][:t,lane]):
                        raise ValueError("Different pre-turn states")
                if not np.array_equal(chosen[:,j],matched[k][:,3*i+2]):
                    raise ValueError("Not the actual trajectory")
            for j in spec["anchors"]:
                if not np.array_equal(chosen[:,j],original[k][:,j]):
                    raise ValueError("Anchor changed")
    predicted = original["applied_action_50hz"][age,source,None]
    actual = matched["applied_action_50hz"][starts,np.arange(len(src))].reshape(-1,3,14)
    err = float(np.abs(predicted-actual[:,:2]).max())
    if not np.isfinite(err) or err>panel.TOL or err!=report["command_max"]:
        raise ValueError("Restoration changed the original action")
    arm_q = arm_indices()
    brakes = brake.proof(path/"matched.npz")
    observations = []
    for i,j in enumerate(source):
        f,y = 3*i,3*i+2
        if not 0<age[i]<original["steps"][j]:
            raise ValueError("Turn outside the original episode")
        if brakes[f] or brakes[f+1]:
            raise ValueError("Original changed")
        result = physical(matched["ctrl"],matched["qpos"],starts,matched["steps"],
                          src,f,y,arm_q,matched["delta"])
        observations.append(fork_air.result(base[j],*trials[f:f+3],result,brakes[y]))
    if (observations!=read(path/"evidence.json")
            or any("tipped" in r["any_new_events"] for r in observations)):
        raise ValueError("Unverified physical response")
    return collect.approved(spec,observations,base,read(path/"ground.json"))


def convert(ctrl,actual,rows,index,home,limits,rates):
    t = torch.cat([torch.arange(r["steps"]) for r in index])
    j = torch.cat([torch.full((r["steps"],),r["source"],dtype=torch.long) for r in index])
    end = ctrl[t,j]
    start = torch.where((t==0)[:,None],home,ctrl[t-1,j])
    nominal = actual[t,j,:12]
    if not torch.equal(rows[:,-14:], actual[t,j].half()):
        raise ValueError("Not the applied command")
    q = rows[:,targets.PROPRIO:targets.PROPRIO+12].float()
    anchor = targets.normalize(q,home,limits)
    clipped = (anchor+(nominal-anchor).clamp(-.5,.5)).clamp(-1,1)
    prior_goal = targets.normalize(start,home,limits)
    ref = targets.normalize(end,home,limits)
    velocity = (end-start)/(rates*targets.PERIOD)
    test = targets.verify_path(start,end,nominal,clipped,ref,velocity,home,limits,rates)
    correction = torch.cat((prior_goal,velocity.clamp(-1,1)),1)
    estimated = targets.radians(prior_goal,home,limits)+rates*targets.PERIOD*correction[:,12:]
    test["roundtrip"] = float((estimated-end).abs().max())
    if test["roundtrip"]>targets.MAX_ERROR:
        raise ValueError("Servo labels do not reconstruct the physical movement")
    return correction,test


def verify(root,name,table,gate,home,limits,rates):
    path = root/name
    spec = collect.fixed(root,name,table,gate)
    report = read(path/"summary.json")
    if (read(root/(name+"-end.json")).get("result")!="verified_paired_demos"
            or spec!=read(path/"plan.json") or any(report[k]!=v for k,v in spec.items())
            or report["execution_hz"]!=50 or report["inputs"]!={k:list(v) for k,v in collect.INPUTS.items()}
            or report["layout"]!=list(collect.WIDTHS) or report["student_updates"] or report["ppo_updates"]
            or set(report["evidence"])!={p.name for p in path.iterdir() if p.name!="summary.json"}
            or any(Path(f).name!=f or sha(path/f)!=h for f,h in report["evidence"].items())):
        raise ValueError("Incorrect membership or modified demonstration")
    sources,rejected = replay(path,spec,report)
    index = read(path/"index.json")
    if (not sources or sources!=report["accepted"] or report["rejected"]!=rejected
            or sources!=[r["source"] for r in index] or len(index)!=report["scenes"]
            or any(r["seed"]!=spec["seed"] or r["mode"]!=(2 if r["source"] in spec["admitted"] else 0)
                   for r in index)):
        raise ValueError("Wrong training sources")
    trace = bp.verify_replay(path,index)
    rows = load(path/"examples.pt")
    checks = brake.proof(path/"ground.npz")
    flags = bp.audit_labels(rows,index,trace,checks)
    if (not torch.equal(flags,load(path/"servo_changed.pt")) or checks!=read(path/"brakes.json")
            or rows.dtype!=torch.float16 or not torch.isfinite(rows).all() or len(rows)!=report["rows"]
            or int(flags.sum())!=report["changed_samples"]):
        raise ValueError("Unexpected timing, messages or interventions")
    with np.load(path/"ground.npz") as z:
        delta,errors = convert(torch.from_numpy(z["ctrl"][:,:,2:]),torch.from_numpy(z["applied_action_50hz"]),
                               rows,index,home,limits,rates)
    pivot = torch.cat([torch.full((r["count"],),bool(r["mode"])) for r in index])
    summary = dict(version=collect.VERSION,job=name,seed=spec["seed"],pool=spec["pool"],
                   sources=sources,active=[r["source"] for r in index if r["mode"]],
                   scenes=len(sources),rows=len(rows),pivot_rows=int(pivot.sum()),changed=int(flags.sum()),
                   report_sha=sha(path/"summary.json"),checker=sha(Path(__file__)),servo=errors,test="sealed")
    return summary,(rows,delta,pivot)


def audit(root,job):
    table,gate = fast_gate.authorized(root)
    _,_,home,limits = targets.calibration(root)
    rates = torch.tensor(read(root/targets.LEDGER/"verified.json")["train"]["rates"])
    folder = root/CHECKS
    folder.mkdir(exist_ok=True)
    output = folder/(job+".json")
    if output.exists():
        raise ValueError("Duplicate audit")
    info,_ = verify(root,job,table,gate,home,limits,rates)
    save(output,info)
    print({k:v for k,v in info.items() if k not in ("sources","active","report_sha","checker")})


if __name__=="__main__":
    root,job = sys.argv[1:]
    torch.set_num_threads(2)
    audit(Path(root),job)
