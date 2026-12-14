"""3.3.4-R1. Collect fresh full-rate ground episodes from approved training cases.

The labels are executed 14-D actions. Neither the teacher plan nor actuator
diagnostics enter examples.pt, which uses only the point student contract.
"""
import sys
import numpy as np
import torch

from harbor.pointgoal.core import sha
from harbor.pointgoal.environment import _sample_cases
from harbor.pointgoal.evaluation import _score
from . import brake, panel
from .bounded_gate import authorized
from .bounded_study import ARCHIVE
from .capacity import reserve
from .evidence import read, save
from .learn import load, save as save_weights
from .night import Run
from .point_demos import INPUTS, WIDTH, WIDTHS, pack, unpack, select_rows
from .point_set import audit_scene, stats
from .turn import Window


STREAMS = {"batch00":8200401, "additional01":8200402}
EVIDENCE = ("plan.json","ground.npz","ground.json","brakes.json","index.json")


def evidence_hashes(folder):
    return {f:sha(folder/f) for f in EVIDENCE}


def verify_replay(folder,index):
    """Independently reconstruct clean scores, terminations, and one-shot decisions."""
    scores = read(folder/"ground.json")
    with np.load(folder/"ground.npz") as z:
        inputs = {k:z[k] for k in ("steps","initial_error_m","initial_pose","error_m",
                  "box_pose_50hz","height_m","goal","rotation","start","armor_impulse_Ns",
                  "wrist_end_N","chassis_hit_50hz","dropped","tipped")}
        trace = {k:z[k] for k in ("applied_action_50hz","delta","done","ready","choice")}
        if (not trace["done"].any(0).all() or not np.array_equal(
                trace["done"].argmax(0)+1,inputs["steps"])
                or not np.array_equal(z["source"],np.arange(panel.N)) or z["branch_frame"].any()
                or not (z["task"]=="Air").all()):
            raise ValueError("Unexpected demonstration prefix, order or episode end")
        rows = _score(inputs,z["task"],"box")
        for j,(row,saved) in enumerate(zip(rows,scores,strict=True)):
            if saved["source"]!=j or any(saved[k]!=v for k,v in row.items()):
                raise ValueError("Ground replay disagrees with archived score")
    for row in index:
        n,j = row["steps"],row["source"]
        if not rows[j]["clean_carry"] or n!=inputs["steps"][j]:
            raise ValueError("Truncated or failed demonstration")
        live = np.flatnonzero(trace["ready"][:n,j])
        # Control32.after clears choice on the terminal transition.
        expected = np.zeros(n,dtype=int)
        if row["mode"]:
            if live.tolist()!=[row["turn"]]:
                raise ValueError("Incorrect intervention timestamp")
            expected[row["turn"]:n-1] = 2
        if not np.array_equal(trace["choice"][:n,j],expected):
            raise ValueError("Recorded pivot selection differs from metadata")
    return trace


def audit_labels(data, meta, trace, brake_log):
    flags, seen = [], set()
    steps = trace["done"].argmax(0)+1
    offset = 0
    for row in meta:
        j = row["source"]
        if (j in seen or row["offset"] != offset or row["mode"] not in (0,2)
                or brake_log[j] or row["count"] != row["steps"]):
            raise ValueError("Unapproved, repeated or post-loss demonstration")
        seen.add(j)
        sample = data[offset:offset+row["count"]]
        valid = audit_scene(row,sample,trace["applied_action_50hz"],trace["delta"],steps,stride=1)
        if row["mode"] and not (valid.any() and row["first_support"] <= row["turn"] <= row["servo_start"]):
            raise ValueError("Incorrect transfer timing")
        flags.append(valid)
        offset += len(sample)
    if offset != len(data):
        raise ValueError("Unexpected extra student rows")
    return torch.cat(flags)


@torch.inference_mode()
def collect(run, gate, pool):
    records = [r for r in authorized(run.root,gate) if r["pool"] == pool]
    folder = run.root/pool
    seed = read(folder/"spec.json")["seed"]
    stream = STREAMS[pool]
    if not records or any(r["seed"] != seed for r in records):
        raise ValueError("No eligible training data")
    dest = run.root/run.name
    dest.mkdir()
    run.archive(ARCHIVE+["bounded_gate.py","bounded_points.py","point_demos.py","point_set.py"])
    admitted = {r["source"] for r in records if r["positive"]}
    anchors = {r["source"] for rep in range(3)
               for r in read(folder/f"floor-{rep}.json") if r["clean_carry"]}
    columns = sorted(anchors|admitted)
    planned = [2 if j in admitted else 0 for j in range(panel.N)]
    save(dest/"plan.json",dict(test="sealed",seed=seed,pool=pool,admitted=sorted(admitted),
        anchors=sorted(anchors),stream=stream,gate=gate,version=brake.VERSION,columns=columns))
    run.status(stage="training_demos_50hz",n=len(columns),proposed=len(admitted),pool=pool)
    with reserve():
        env, actor = panel._model(panel.N, seed)
    rng = torch.Generator(device=env.device).manual_seed(seed)
    cases = _sample_cases(torch.ones_like(env.ids), "box", rng, "train")
    noise = panel.clouds(cases[0], stream)
    static = panel._start(env,seed,cases)
    old = load(folder/"static.pt")
    for k in ("size","goal","rotation","start","initial_qpos","scoring_goal","scoring_points"):
        torch.testing.assert_close(static[k].cpu(),old[k],rtol=0.,atol=0.)
    inputs = torch.empty((panel.H,len(columns),WIDTH-14),dtype=torch.float16,device=env.device)
    idx = env.ids.new_tensor(columns)
    plan = env.ids.new_tensor(planned)
    window = Window(env.ids)
    first = torch.full_like(plan,-1)
    def decide(x):
        return torch.where(brake.permitted(x),plan,0)
    def choose(c,obs,t):
        inputs[t].copy_(pack({k:obs[k].index_select(0,idx) for k in INPUTS}))
        first.masked_fill_(c.ready_mask & (first<0),t)
        return window.act(c,obs,decide)
    with brake.controller():
        trace, steps = panel._roll(env,actor,noise,run.check,choose=choose)
        if env.p.history_t.any() or not torch.isfinite(window.x).all():
            raise ValueError("Insufficient capacity or invalid observations")
        scores = panel._score_save(dest/"ground",trace,static,np.arange(panel.N),np.zeros(panel.N,int))
    run.check()
    checks = brake.proof(dest/"ground.npz")
    if any(scores[j]["tipped"] and scores[j]["changed"] for j in admitted):
        raise ValueError("Active tip in demonstration rollouts")
    kept = [i for i,j in enumerate(columns) if checks[j] is None]
    usable = [columns[i] for i in kept]
    data,meta,rejected = select_rows(scores,trace,usable,planned,inputs[:,kept].cpu(),
                                     first.cpu().tolist(),stride=1)
    rejected.extend(dict(source=j,reason="loss_latch") for j in columns if checks[j] is not None)
    save(dest/"brakes.json",checks)
    at = window.at.cpu().tolist()
    for r in meta:
        r["turn"] = at[r["source"]] if r["mode"] else None
        r["seed"] = seed
    flags = audit_labels(data,meta,trace,checks)
    file = dest/"examples.pt"
    mask = dest/"servo_changed.pt"
    save_weights(file,data)
    save_weights(mask,flags)
    saved = load(file)
    if not torch.equal(saved,data) or not torch.equal(flags,load(mask)):
        raise ValueError("Mismatched saved training data")
    unpack(saved)
    replay = verify_replay(dest,meta)
    if not torch.equal(flags,audit_labels(saved,meta,replay,checks)):
        raise ValueError("Archived intervention mask mismatch")
    save(dest/"index.json",meta)
    report = dict(version=brake.VERSION,seed=seed,pool=pool,gate=gate,stream=stream,
          test="sealed",student_updates=0,role="offline_training_demonstrations",scenes=len(meta),
          active_scenes=sum(r["mode"]==2 for r in meta),rows=len(data),changed_samples=int(flags.sum()),
          rejected=rejected,simulated_steps=steps,inputs=INPUTS,columns=WIDTHS,stride=1,execution_hz=50,
          examples_sha=sha(file),mask_sha=sha(mask),evidence=evidence_hashes(dest),**stats(saved,flags))
    save(dest/"summary.json",report)
    run.status(trajectories=len(meta), rows=len(data), changed=int(flags.sum()))
    return "student_50hz_verified"


if __name__ == "__main__":
    root,job,gate,pool = sys.argv[1:]
    Run(root,job,1800).execute(collect,gate,pool)
