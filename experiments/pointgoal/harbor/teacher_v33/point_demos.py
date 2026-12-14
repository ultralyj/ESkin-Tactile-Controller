"""3.3.2. Export only clean, ground-start training demonstrations to the point student.

An offline simulation teacher chooses one robust option from TRAINING scenes.
The student file contains exactly pre-action cloud, proprioception, skin and
the normalized 14-D executed command. Metadata lives in a separate index.
"""
from pathlib import Path
import sys
from unittest.mock import patch

import torch
import numpy as np

from harbor.pointgoal.core import sha
from harbor.pointgoal.demos import INPUTS, WIDTH, WIDTHS
from harbor.pointgoal.student import validate_inputs
from harbor.pointgoal.environment import _sample_cases
from . import panel
from .capacity import NCONSTRAINT, reserve
from .evidence import read, save
from .hold import Hold
from .hold_data import permissions, VERSION
from .learn import load, save as save_weights
from .night import Run
from .ranker import ARCHIVE

STRIDE = 4  # save 12.5 Hz samples of a 50 Hz controller
DEMO_SEEDS = {"demos01": 8345001, "demos02": 8345101, "demos03": 8345201, "demos04": 8345301}


def pack(rows):
    """Use an explicit whitelist. Privileged signals can never become student columns."""
    legal = {k: rows[k] for k in INPUTS}
    validate_inputs(legal)
    return torch.cat([v.flatten(1) for v in legal.values()], 1)


def unpack(data):
    if data.ndim != 2 or data.shape[1] != WIDTH or not len(data) or not torch.isfinite(data).all():
        raise ValueError("Missing, incomplete or non-finite demonstrations")
    *inputs, commands = data.split(WIDTHS, dim=1)
    obs = {k:x.view(-1, *shape) for (k, shape), x in zip(INPUTS.items(), inputs, strict=True)}
    validate_inputs(obs)
    if commands.shape[1] != 14 or (commands.abs() > 1.001).any():
        raise ValueError("Command range or dimension error")
    return obs, commands


def select_rows(scores, trace, columns, actions, inputs, decision, stride=STRIDE):
    kept, meta, skipped = [], [], []
    total = 0
    for k, j in enumerate(columns):
        row = scores[j]
        ended = np.flatnonzero(trace["done"][:, j])
        if not len(ended):
            raise ValueError("Truncated demonstration without episode end")
        step = int(ended[0])+1
        live = slice(0, step)
        if not row["clean_carry"]:
            skipped.append(dict(source=j, reason="not_clean"))
            continue
        mode = actions[j]
        actual = np.flatnonzero(trace["delta"][live, j] > 1e-5)
        if mode and (not len(actual) or not row["arm_changed"] or decision[j] < 0):
            skipped.append(dict(source=j, reason="no_confirmed_servo_change"))
            continue
        if (not mode and row["changed"]) or (mode and int(actual[0]) < decision[j]):
            raise ValueError("Inconsistent demonstration action")
        frames = np.arange(0, step, stride)
        y = torch.from_numpy(trace["applied_action_50hz"][frames, j]).half()
        sample = torch.cat((inputs[:len(frames), k], y), 1)
        kept.append(sample)
        meta.append(dict(source=j, mode=mode, steps=step, offset=total, count=len(frames),
                         first_support=int(decision[j]), servo_start=int(actual[0]) if len(actual) else None,
                         changed_samples=int((trace["delta"][frames, j] > 1e-5).sum()),
                         min_error_m=row["min_error_m"], hit_s=row["first_s"]))
        total += len(sample)
    if not kept:
        raise ValueError("No valid clean demonstrations")
    return torch.cat(kept), meta, skipped


@torch.inference_mode()
def collect(run, gate_name, pool):
    rows, blocked = permissions(run.root, gate_name)
    rows = [r for r in rows if r["pool"] == pool]
    if not rows or any(r["action"] in blocked for r in rows):
        raise ValueError("Unverified pool or blocked action")
    dest = run.root/run.name
    dest.mkdir()
    run.archive(ARCHIVE + ["point_demos.py", "capacity.py"])
    folder = run.root/pool
    seed = read(folder/"spec.json")["seed"]
    stream = DEMO_SEEDS[run.name]
    if any(r["seed"] != seed for r in rows) or stream == seed+1:
        raise ValueError("Training pool mismatch")
    actions = [0]*panel.N
    for r in rows:
        actions[r["source"]] = r["action"]
    # Include trusted anchors even when a previous F run had no verified restore.
    known_stable = {s["source"] for rep in range(3)
                    for s in read(folder/f"floor-{rep}.json") if s["clean_carry"]}
    columns = sorted(known_stable | {j for j, m in enumerate(actions) if m})
    save(dest/"frozen.json", dict(version=VERSION, gate=gate_name, training_pool=pool, seed=seed,
                                 stream=stream, selected=columns, actions=actions, test="sealed"))
    run.status(stage="ground_demo", scenes=len(columns), nonzero=sum(bool(a) for a in actions))
    with reserve():
        env, actor = panel._model(panel.N, seed)
    rng = torch.Generator(device=env.device).manual_seed(seed)
    cases = _sample_cases(torch.ones_like(env.ids), "box", rng, "train")
    noise = panel.clouds(cases[0], stream)
    static = panel._start(env, seed, cases)
    old = load(folder/"static.pt")
    for k in ("size", "goal", "rotation", "start", "initial_qpos", "scoring_goal", "scoring_points"):
        torch.testing.assert_close(static[k].cpu(), old[k], rtol=0., atol=0.)
    intervals = (panel.H+STRIDE-1)//STRIDE
    inputs = torch.empty((intervals, len(columns), WIDTH-14), dtype=torch.float16, device=env.device)
    col = env.ids.new_tensor(columns)
    plan = env.ids.new_tensor(actions)
    decision = torch.full_like(plan, -1)
    def select(c, obs, t):
        if t % STRIDE == 0:
            inputs[t//STRIDE].copy_(pack({k:obs[k].index_select(0, col) for k in INPUTS}))
        c.ready_mask &= decision < 0
        decision.masked_fill_(c.ready_mask, t)
        return plan
    with patch.object(panel, "Control32", Hold):
        trace, steps = panel._roll(env, actor, noise, run.check, choose=select)
    if env.p.history_t.any():
        raise ValueError("Physics scratch exceeded during demonstration")
    run.check()
    scores = panel._score_save(dest/"ground", trace, static, np.arange(panel.N), np.zeros(panel.N, int))
    data, meta, skipped = select_rows(scores, trace, columns, actions, inputs.cpu(), decision.cpu().tolist())
    unpack(data)
    file = dest/"point_student.pt"
    save_weights(file, data)
    stored = load(file)
    obs, command = unpack(stored)
    if not torch.equal(data, torch.cat((pack(obs), command), 1)):
        raise ValueError("Student input or label round trip failed")
    counts = [sum(v["mode"] == j for v in meta) for j in range(6)]
    report = dict(version=VERSION, role="offline_training_demonstrations", pool=pool, seed=seed,
                  surface_seed=stream, test="sealed", student_updates=0, simulated_steps=steps,
                  njmax=NCONSTRAINT,
                  inputs=INPUTS, columns=WIDTHS, stride=STRIDE, execution_hz=50, rows=len(data),
                  scenes=len(meta), modes=counts, controlled_scenes=sum(counts[1:]),
                  controlled_samples=sum(r["changed_samples"] for r in meta), sha=sha(file),
                  index=meta, rejected=skipped)
    save(dest/"index.json", report)
    run.status(demo_rows=len(data), clean_demonstrations=len(meta), modes=counts)
    return "student_format_verified"


if __name__ == "__main__":
    root, job, gate, pool = sys.argv[1:]
    Run(root, job, 1600).execute(collect, gate, pool)
