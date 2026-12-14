"""3.3.6-P4. Preserve the executed reference across a point-student takeover.

The model never receives a simulator control register. Its initial reference is
recomputed from the entire issued-action history and static slew calibration.
The saved register is compared only by the offline verifier.
"""
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

from harbor.pointgoal import core, evaluation
from harbor.pointgoal.student import validate_inputs
from . import fork_air, point_full as study, servo_targets as target, student_turn as old
from .capacity import reserve
from .evidence import read,save
from .night import Run


AIR = "air03"
BASE = "bc05"
FILES = list(dict.fromkeys(study.FILES+old.FILES+["history_handoff.py"]))


def reconstruct(commands,age,home,limits,rates):
    """Use only the command stream leading up to (and excluding) each takeover."""
    lengths = np.asarray(age)
    if (commands.ndim!=3 or commands.shape[2]!=12 or len(lengths)!=commands.shape[1]
            or min(lengths)<1 or max(lengths)>len(commands)):
        raise ValueError("Input prefix incomplete")
    low,high = limits.T
    step = rates*target.STEP
    current = np.broadcast_to(home,(len(lengths),12)).copy()
    values = np.empty((max(lengths),len(lengths),12),np.float32)
    for t in range(max(lengths)):
        valid = t<lengths
        command = np.where(valid[:,None],commands[t],0.)
        if not np.isfinite(command).all() or np.max(np.abs(command))>1.00001:
            raise ValueError("Nonfinite or out-of-range issued command")
        goal = home+command*np.where(command>=0,high-home,home-low)
        for _ in range(target.HOPS):
            current = np.where(valid[:,None],current+np.clip(goal-current,-step,step),current)
        values[t] = current
    return values


def history(folder,source,age,env):
    rates = env.p.rates[0].cpu()
    limits = env.p.limits.cpu()
    home = env.ready.cpu()
    with np.load(folder/"ground.npz") as z:
        commands = z["applied_action_50hz"][:,source,:12]
        refs = reconstruct(commands,age,home.numpy(),limits.numpy(),rates.numpy())
        live = np.arange(len(refs))[:,None]<age
        measured = z["ctrl"][:len(refs),source,2:]
        error = float(np.abs(refs[live]-measured[live]).max())
        if not np.isfinite(error) or error>target.MAX_ERROR:
            raise ValueError("Command history does not recover physical references")
    prev = target.normalize(torch.from_numpy(refs[-1]),home,limits)
    return prev.to(env.device),dict(frames=int(live.sum()),max_error_rad=error,
                                    method="past issued commands and calibrated 2ms limits")


class First:
    def __init__(self,net,prev):
        self.net,self.prev = net,prev

    def __call__(self,obs):
        validate_inputs(obs)
        if self.prev is not None:
            p = obs["proprio"]
            obs = {**obs,"proprio":torch.cat((p[:,:33],self.prev,p[:,-2:]),1)}
            self.prev = None
        return self.net(obs)


def verify(root):
    result = read(root/BASE/"result.json")
    air = read(root/AIR/"result.json")
    spec = air["spec"]
    if (read(root/(BASE+"-end.json")).get("result")!="recorded_full_diagnostic" or result["new_tips"]
            or result["test"]!="sealed" or result["plan"]["version"]!=study.VERSION or result["ppo_updates"]
            or result["supervised_updates"]!=4*study.bc.STEPS or result["plan"]["dev"]!=study.DEV
            or read(root/(AIR+"-end.json")).get("result")!="paired_forks_recorded" or air["new_tips"]
            or spec["test"]!="sealed" or spec["split"]!="dev" or spec["dev_seed"]!=fork_air.SOURCES[AIR]
            or spec["protocol"]!=core.sha(Path(fork_air.__file__))
            or spec["dev_seed"] in {study.DEV,*(r["seed"] for r in result["plan"]["records"].values())}
            or air["snapshot_sha"]!=core.sha(root/AIR/"state.pt")
            or air["choices_sha"]!=core.sha(root/AIR/"choices.json")):
        raise ValueError("Incompatible replay, seed or training study")
    keys = [f"{s}-{k}" for s in study.bc.SEEDS for k in study.RECIPES]
    checks = {k:core.sha(root/BASE/(k+".pt")) for k in keys}
    if any(v!=result["fit"][k]["sha"] for k,v in checks.items()):
        raise ValueError("Changed actor")
    return dict(version=study.VERSION,study=BASE,development=AIR,checkpoints=checks,test="sealed",
                snapshot=air["snapshot_sha"],seed=spec["dev_seed"],noise=spec["noise"],n=air["selected"],
                inputs=list(old.INPUTS),source_digest=core.digest(),action_dim=14,
                source_replays={k:core.sha(root/AIR/k) for k in ("ground.npz","matched.npz","matched.json")})


@torch.inference_mode()
def evaluate(run):
    root = run.root
    folder = root/AIR
    dest = root/run.name
    dest.mkdir()
    run.archive(FILES)
    plan = verify(root)
    save(dest/"protocol.json",plan)
    store = core.load(folder/"state.pt")
    src,age = store["source"],store["age"]
    choices = read(folder/"choices.json")
    if (len(src)!=plan["n"] or src.tolist()!=[v["source"] for v in choices]
            or age.tolist()!=[v["age"] for v in choices] or not all(v["selected"]["region"] for v in choices)):
        raise ValueError("Incomplete eligible set")
    width = len(plan["checkpoints"])
    lane = old.lane_plan(len(src),width)
    run.status(stage="restore_point_history",sources=len(src),lanes=len(lane))
    with reserve():
        env,alg = core.build("student",len(lane),plan["seed"],train=False)
    idx = env.ids.new_tensor(lane)
    cols,starts = src.numpy()[lane],age.numpy()[lane]
    ids,when = src.to(env.device)[idx],age.to(env.device)[idx]
    bank = old.SensorBank(env,SimpleNamespace(env=env))
    obs = old.confirm_inputs(env,bank,store,idx,when)
    static = store["static"]
    with np.load(folder/"ground.npz") as z:
        if (z["steps"][cols]<=starts).any():
            raise ValueError("Used terminal prefix")
        for k,v in (("qpos",env.p.q),("ctrl",env.p.ctrl),("applied_action_50hz",obs["proprio"][:,-14:])):
            np.testing.assert_allclose(z[k][starts-1,cols],v.cpu().numpy(),rtol=0,atol=1e-6)
    prev,check = history(folder,src.numpy(),age.numpy(),env)
    actors = []
    summary = read(root/BASE/"result.json")
    rates = env.p.rates[0].clone()
    if not torch.equal(rates,env.p.rates[-1]) or not torch.equal(
            rates.cpu(),torch.tensor(summary["plan"]["source"]["rates"])):
        raise ValueError("Slew calibration changed")
    for name in plan["checkpoints"]:
        body = deepcopy(alg.get_policy())
        model = study.bind(body,root/BASE/(name+".pt"),rates,summary)
        if not torch.equal(body.home,env.ready) or not torch.equal(body.limits,env.p.limits):
            raise ValueError("Joint calibration changed")
        actors.append(First(model,prev))
    noise = old.panel.clouds(static["size"].to(env.device),plan["noise"])
    run.status(stage="full_student_handoff",sources=len(src),lanes=len(lane))
    suffix,max_error = old.simulate(run,env,noise,ids,when,actors)
    with np.load(folder/"ground.npz") as z:
        prefix = {k:z[k] for k in suffix}
    replay = old.panel.splice(prefix,suffix,cols,starts)
    replay.update({k:v.numpy()[cols] for k,v in static.items()})
    replay.update(source=cols,branch_frame=starts,task=np.full(len(cols),"Air"),
                  steps=replay["done"].argmax(0)+1)
    if (replay["steps"]<=starts).any() or not replay["done"].any(0).all():
        raise ValueError("Student control time invalid")
    rows = evaluation._score(replay,replay["task"],"box")
    keys = list(plan["checkpoints"])
    for i,row in enumerate(rows):
        row.update(source=int(cols[i]),age=int(starts[i]),policy=keys[i%width])
    np.savez(dest/"student.npz",**replay)
    save(dest/"student.json",rows)
    scores = {name:old.summary(replay,rows,width,k) for k,name in enumerate(keys)}
    with np.load(folder/"matched.npz") as z:
        matched = {k:z[k] for k in ("source","branch_frame","steps","height_m","armor_impulse_Ns")}
    if (not np.array_equal(matched["source"],np.repeat(src.numpy(),3))
            or not np.array_equal(matched["branch_frame"],np.repeat(age.numpy(),3))):
        raise ValueError("Teacher and student starts differ")
    teacher = read(folder/"matched.json")
    controls = {k:old.summary(matched,teacher,3,i) for i,k in enumerate(("F","Frepeat","R1"))}
    if plan!=verify(root):
        raise ValueError("Changed accepted roster")
    tips = {name:[r["source"] for r in rows[k::width] if r["tipped"]] for k,name in enumerate(keys)}
    save(dest/"result.json",dict(protocol=plan,teacher=controls,students=scores,reference_check=check,
         max_execution_error=max_error,replay_sha=core.sha(dest/"student.npz"),tipped=tips,
         rows_sha=core.sha(dest/"student.json"),supervised_updates=0,ppo_updates=0,test="sealed"))
    return "handoff_student_tipped" if any(tips.values()) else "turn_handoff_measured"


if __name__=="__main__":
    Run(sys.argv[1],"handoff02",1800).execute(evaluate)
