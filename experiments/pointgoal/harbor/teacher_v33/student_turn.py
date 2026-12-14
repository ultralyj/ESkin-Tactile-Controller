"""3.3.4-P2. Student-only continuation from a common real teacher state.

The snapshot transfers physical state, counters and the student observation
cache. No teacher feature, mode bit or diagnostic result enters the actor.
"""
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from harbor.pointgoal import core, evaluation
from harbor.pointgoal.environment import limit_student_action
from harbor.pointgoal.student import validate_inputs
from harbor.pointgoal_v3.bank import Bank, Snapshot, _ENV
from . import panel, point_probe, fork_air
from .capacity import reserve
from .evidence import read, save, HAZARDS
from .night import Run


VERSION="3.3.4-P2"
AIR="air02"
INPUTS=point_probe.INPUTS
METRICS=("success","clean_carry","dropped",*HAZARDS)
FILES=["student_turn.py","point_probe.py","fork_air.py","capacity.py","night.py","PLAN.md"]


class SensorBank(Bank):
    def _live(self):
        env=self.env
        sample=env.get_observations()
        validate_inputs(sample)
        if env.role!="student" or env.auto_reset or env.feedback is not None:
            raise ValueError("Native student environment required")
        live=self.fixed.copy()
        live.update(("env."+k,getattr(env,k)) for k in _ENV)
        live.update(("obs."+k,sample[k]) for k in INPUTS)
        return live


def lane_plan(n,policies):
    if n<1 or n*policies>panel.N or policies!=4:
        raise ValueError("Unexpected number of cases or policies")
    return np.repeat(np.arange(n),policies)

def support(view,lanes,rows,horizon):
    """Separate early terminations. Do not silently keep successes alive."""
    cols=np.asarray(lanes)
    tick=view["branch_frame"][cols]+horizon-1
    alive=tick<view["steps"][cols]-1
    take=cols[alive]
    t=tick[alive]
    arms=view["armor_impulse_Ns"][t,take]
    both=arms[:,:2]+arms[:,2:4]
    dual=(both[:,:,0]>2e-5).all(1)
    held=dual & (both[:,:,1]>0.).all(1) & (view["height_m"][t,take]>.05)
    early_hit=sum(bool(rows[i]["success"]) for i in cols[~alive])
    return dict(active=int(alive.sum()),supported=int(held.sum()),dual=int(dual.sum()),
                ended_success=early_hit,ended_failure=int((~alive).sum())-early_hit)


def summary(view,rows,width,k):
    lanes=np.arange(k,len(rows),width)
    if len(set(view["source"][lanes].tolist()))!=len(lanes):
        raise ValueError("Duplicate source")
    return dict(scenes=len(lanes),**{key:sum(bool(rows[i][key]) for i in lanes) for key in METRICS},
                at_200ms=support(view,lanes,rows,10),at_1s=support(view,lanes,rows,50))


def verify(root,bc):
    job=root/bc
    doc=read(job/"result.json")
    plan=doc["plan"]
    if (read(root/(bc+"-end.json")).get("result")!="student_probe_recorded"
            or plan["version"]!=point_probe.VERSION or plan["point_model"]!=core.digest()
            or plan["test"]!="sealed" or plan["dev"]!=point_probe.DEV or doc["ppo_updates"]
            or doc["supervised_updates"]!=4*point_probe.STEPS):
        raise ValueError("Incomplete first student check")
    source=root/AIR
    learned=read(source/"result.json")
    spec=learned["spec"]
    if (read(root/(AIR+"-end.json")).get("result")!="paired_forks_recorded"
            or learned["new_tips"] or spec["split"]!="dev" or spec["dev_seed"]!=fork_air.SOURCES[AIR]
            or spec["test"]!="sealed" or spec["dev_seed"] in (plan["dev"],plan["train"]["seed"],
                                                               plan["off_source"]["seed"])
            or spec["protocol"]!=core.sha(Path(fork_air.__file__))
            or learned["choices_sha"]!=core.sha(source/"choices.json")
            or learned["snapshot_sha"]!=core.sha(source/"state.pt")):
        raise ValueError("Development fork incomplete or changed")
    checks={}
    for seed in point_probe.SEEDS:
        for name in point_probe.POLICIES:
            key=f"{seed}-{name}"
            facts=doc["fit"][key]
            if (facts["seed"]!=seed or facts["policy"]!=name or facts["batches"]!=point_probe.STEPS
                    or facts["sha"]!=core.sha(job/(key+".pt"))):
                raise ValueError("Checkpoint changed")
            checks[key]=facts["sha"]
    return dict(version=VERSION,study=bc,development=AIR,checkpoints=checks,test="sealed",
                roles="teacher prefix; sensor-only continuation",snapshot=learned["snapshot_sha"],
                seed=spec["dev_seed"],noise=spec["noise"],n=learned["selected"],physical_n=panel.N,
                source_digest=core.digest(),inputs=list(INPUTS),action_dim=14,
                source_replays={k:core.sha(source/k) for k in ("ground.npz","matched.npz","matched.json")})


def confirm_inputs(env,bank,storage,idx,age):
    raw=storage["snapshot"]
    keys=bank._live()
    if not set(keys)<=set(raw) or {k[4:] for k in keys if k.startswith("obs.")}!=set(INPUTS):
        raise ValueError("Missing student snapshot entries")
    data=Snapshot({k:raw[k].to(env.device) for k in keys})
    obs=bank.restore(data,env.ids,idx)
    validate_inputs(obs)
    for k in INPUTS:
        if not torch.equal(obs[k],data.data["obs."+k][idx]):
            raise ValueError("Sensor cache mismatch")
    if (not torch.equal(obs["proprio"][:,-14:],env.previous)
            or not torch.equal(obs["proprio"][:,:12],env.p.q[:,env.p.arm_q])
            or not torch.equal(env.episode_length_buf,age)
            or not torch.equal(env.p.ctrl,data.data["p.ctrl"][idx])
            or not torch.equal(env.p.v,data.data["p.v"][idx])
            or not torch.equal(env.p.q,data.data["p.q"][idx])):
        raise ValueError("Initial sensors, time, or physics differ from the recorded state")
    return obs


def simulate(run,env,noise,src,age,actors):
    p=env.p
    n=len(src)
    width=len(actors)
    active=torch.ones_like(src,dtype=torch.bool)
    bad=~active
    peak=env.p.q.new_zeros(n)
    steps=panel.H-int(age.min())
    observations=env.get_observations()
    values={}
    def sample(kind,size,count=128,generator=None):
        if kind!="box" or count!=128 or len(size)!=n:
            raise ValueError("Wrong sensor request")
        return noise[env.episode_length_buf.clamp_max(panel.H),src]
    with patch("tacdex.env.sample_surface",sample):
        for t in range(steps):
            if t%25==0:
                run.check()
            validate_inputs(observations)
            action=torch.stack([actor({k:observations[k][i::width] for k in INPUTS})
                                for i,actor in enumerate(actors)],1).reshape(n,14)
            expected=limit_student_action(action.clamp(-1,1),observations["cloud"])
            observations,_,done,extra=env.step(action)
            m=extra["metrics"]
            diff=(m["applied_action"]-expected).abs().amax(1)
            peak=torch.where(active,torch.maximum(peak,diff),peak)
            bad |= active & (p.history_t.bool() | ~torch.isfinite(action).all(1)
                   | ~torch.isfinite(m["error_m"]) | ~torch.isfinite(p.q).all(1) | ~(diff<=1e-6))
            row=dict(qpos=p.q,ctrl=p.ctrl,applied_action_50hz=m["applied_action"],done=done,
                     box_pose_50hz=torch.cat((p.pos[:,p.box],p.rot[:,p.box].flatten(1)),1),
                     error_m=m["error_m"],height_m=m["height_m"],armor_impulse_Ns=p.armor.tensor,
                     chassis_hit_50hz=m["chassis_hit"].bool(),wrist_end_N=m["wrist_end_N"],
                     dropped=m["dropped"],tipped=m["tipped"])
            for k,v in row.items():
                if not t:
                    values[k]=v.new_zeros((steps,*v.shape))
                values[k][t].copy_(v)
            active &= ~done
            if t%25==24 and (bad.any() or not active.any()):
                break
    if active.any() or bad.any() or p.history_t.any():
        raise ValueError("Student continuation failed or unfinished")
    return {k:v.cpu().numpy() for k,v in values.items()},float(peak.max())

@torch.inference_mode()
def evaluate(run,bc):
    from copy import deepcopy
    root=run.root
    dest=root/run.name
    dest.mkdir()
    run.archive(FILES)
    protocol=verify(root,bc)
    save(dest/"protocol.json",protocol)
    source=root/AIR
    storage=core.load(source/"state.pt")
    src,age=storage["source"],storage["age"]
    choices=read(source/"choices.json")
    width=len(protocol["checkpoints"])
    lane=lane_plan(len(src),width)
    if (len(src)!=protocol["n"] or src.tolist()!=[z["source"] for z in choices]
            or age.tolist()!=[z["age"] for z in choices] or (age<1).any() or (age>=panel.H).any()
            or not all(z["selected"]["region"] for z in choices)):
        raise ValueError("Not the complete set of eligible turns")
    run.status(stage="student_handoff",sources=len(src),lanes=len(lane))
    with reserve():
        env,alg=core.build("student",len(lane),protocol["seed"],train=False)
    actors=[]
    for name in protocol["checkpoints"]:
        model=deepcopy(alg.get_policy())
        model.load_state_dict(core.load(root/bc/(name+".pt")),strict=True)
        if not torch.equal(model.home,env.ready) or not torch.equal(model.limits,env.p.limits):
            raise ValueError("Controller calibration changed")
        actors.append(model.eval())
    idx=env.ids.new_tensor(lane)
    arms=src.to(env.device)[idx]
    when=age.to(env.device)[idx]
    bank=SensorBank(env,SimpleNamespace(env=env))
    obs=confirm_inputs(env,bank,storage,idx,when)
    static=storage["static"]
    noise=panel.clouds(static["size"].to(env.device),protocol["noise"])
    cols,starts=arms.cpu().numpy(),when.cpu().numpy()
    with np.load(source/"ground.npz") as f:
        for key,data in (("qpos",env.p.q),("ctrl",env.p.ctrl),("applied_action_50hz",obs["proprio"][:,-14:])):
            np.testing.assert_allclose(f[key][starts-1,cols],data.cpu().numpy(),rtol=0,atol=1e-6)
        if (f["steps"][cols]<=starts).any():
            raise ValueError("Terminal prefix used")
    run.status(stage="student_after_turn",earliest=int(when.min()))
    suffix,max_error=simulate(run,env,noise,arms,when,actors)
    with np.load(source/"ground.npz") as f:
        prefix={k:f[k] for k in suffix}
    replay=panel.splice(prefix,suffix,cols,starts)
    if not replay["done"].any(0).all():
        raise ValueError("Missing end")
    replay.update({k:v.numpy()[cols] for k,v in static.items()})
    replay.update(source=cols,branch_frame=starts,task=np.full(len(cols),"Air"),
                  steps=replay["done"].argmax(0)+1)
    if (replay["steps"]<=starts).any():
        raise ValueError("No student action")
    rows=evaluation._score(replay,replay["task"],"box")
    keys=list(protocol["checkpoints"])
    for i,row in enumerate(rows):
        row.update(source=int(cols[i]),age=int(starts[i]),policy=keys[i%width])
    np.savez(dest/"student.npz",**replay)
    save(dest/"student.json",rows)
    scores={key:summary(replay,rows,width,k) for k,key in enumerate(keys)}
    with np.load(source/"matched.npz") as data:
        matched={k:data[k] for k in ("source","branch_frame","steps","height_m","armor_impulse_Ns")}
    if (not np.array_equal(matched["source"],np.repeat(src.numpy(),3))
            or not np.array_equal(matched["branch_frame"],np.repeat(age.numpy(),3))):
        raise ValueError("Mismatched teacher comparisons")
    original=read(source/"matched.json")
    controls={name:summary(matched,original,3,k) for k,name in enumerate(("F","Frepeat","R1"))}
    if protocol!=verify(root,bc):
        raise ValueError("Source changed during continuation")
    save(dest/"result.json",dict(protocol=protocol,teacher=controls,students=scores,
         max_execution_error=max_error,replay_sha=core.sha(dest/"student.npz"),
         rows_sha=core.sha(dest/"student.json"),supervised_updates=0,ppo_updates=0))
    return "turn_handoff_measured"


if __name__=="__main__":
    root,job,bc=sys.argv[1:]
    Run(root,job,2100).execute(evaluate,bc)
