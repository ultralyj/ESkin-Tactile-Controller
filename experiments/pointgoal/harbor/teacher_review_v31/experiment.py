"""v3.1.2. Use only independently verified snapshots, then screen."""
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from harbor.pointgoal.core import read, write_json, sha
from harbor.pointgoal_v3 import probe
from harbor.pointgoal_v3.bank import Bank, Snapshot
from harbor.teacher22.edge_control import teacher, freeze
from .control import Control31, NAMES, AUDIT_NAMES, LIMITS, RATES
from .decision import decide

H = probe.H
WIDTH = len(NAMES)
GROUPS = ("loaded", "late", "stable")
STATIC = "size start yaw goal rotation initial_error_m initial_pose initial_qpos scoring_points target_world scoring_goal".split()


def fetch(path, device):
    data = torch.load(path, map_location=device, weights_only=True)
    state = data["control.state"]
    assert not state.count_nonzero()
    data["control.state"] = state.new_zeros((len(state), 5))
    return Snapshot(data)


@torch.inference_mode()
def simulate(env, actor, surface, source, budget, starts, snapshot, index, valid=False):
    device = env.p.q.device
    p = env.p
    c = Control31(env, actor)
    bank = Bank(env, c)
    n = env.num_envs
    src = torch.as_tensor(source, dtype=torch.long, device=device)
    start = torch.as_tensor(starts, device=device)
    count = 50 if valid else H-int(starts.min())
    active = torch.ones(n, device=device, dtype=torch.bool)
    obs = bank.restore(snapshot, env.ids, torch.as_tensor(index, device=device))
    assert torch.equal(env.episode_length_buf, start) and obs["supported"].all()

    def sample(kind, size, count=128, generator=None):
        if kind != "box" or count != 128 or len(size) != n:
            raise RuntimeError("Unexpected sensor sampling call")
        return surface[env.episode_length_buf.clamp_max(H), src]

    def pose():
        return torch.cat((p.pos[:, p.box], p.rot[:, p.box].flatten(1)), 1)

    trace = {}
    invalid = torch.zeros_like(active)
    with patch("tacdex.env.sample_surface", sample):
        for t in range(count):
            if t % 25 == 0:
                budget.check()
            if not valid:
                c.elapsed = env.episode_length_buf-start
            c.features(obs)
            loaded = obs["supported"][:, 0].clone()
            action = c.act(obs, None)
            obs, _, done, extra = env.step(action)
            m = extra["metrics"]
            error, delta = c.after(m["applied_action"], done)
            invalid |= active & (p.history_t.bool() | ~torch.isfinite(p.q).all(1)
                                 | ~torch.isfinite(action).all(1) | ~torch.isfinite(m["error_m"])
                                 | ~(error <= 1e-6))
            a = p.armor.tensor
            invalid |= active & ~torch.isfinite(c.audit).all(1)
            frame = dict(qpos=p.q, ctrl=p.ctrl, targets=p.targets, applied_action_50hz=m["applied_action"],
                         box_pose_50hz=pose(), armor_impulse_Ns=a, error_m=m["error_m"],
                         height_m=m["height_m"], chassis_hit_50hz=m["chassis_hit"].bool(),
                         wrist_end_N=m["wrist_end_N"], dropped=m["dropped"], tipped=m["tipped"],
                         gate=c.gate[:, 0], audit=c.audit, slip_m_s=obs["teacher"][:, 19:21], tips=obs["kinematics"][:, :6], prior_load=loaded, done=done,
                         offset=c.state, delta=delta, saturated=c.saturated)
            for k, v in frame.items():
                if t == 0:
                    trace[k] = v.new_empty((count, *v.shape))
                trace[k][t].copy_(v)
            active &= ~done
            budget.steps += n
            if t % 200 == 199 or t == 2:
                if invalid.any():
                    raise RuntimeError(f"Invalid slots {env.ids[invalid][:8].tolist()}")
                print("frame", t+1, n, "elapsed", round(budget.elapsed(), 1), flush=True)
    if invalid.any() or (not valid and active.any()):
        raise RuntimeError("Invalid physics, motion guard or missing terminal")
    return {k: v.cpu().numpy() for k, v in trace.items()}


def validate(orig, trials, src, age):
    rows = []
    for tr in (*orig, *trials):
        tr["dual"], tr["support"] = probe.paired_events(tr)
        tr["wrist"] = tr["wrist_end_N"] > 0
    events = ("dual", "support", "prior_load", "dropped", "done", "chassis_hit_50hz", "wrist", "tipped")
    for j, (s, a) in enumerate(zip(src, age)):
        z = slice(a, a+50), s
        target = orig[0]["qpos"][z]
        spread = max(float(np.abs(target-direct["qpos"][z]).max()) for direct in orig[1:])
        err = max(float(np.abs(target-tr["qpos"][:, j]).max()) for tr in trials)
        cmd = max(float(np.abs(orig[0]["applied_action_50hz"][a, s]-tr["applied_action_50hz"][0, j]).max())
                  for tr in trials)
        event_delta = {}
        for k in events:
            y = orig[0][k][z]
            allowed = max(int(np.count_nonzero(y != direct[k][z])) for direct in orig[1:])
            diff = max(int(np.count_nonzero(y != tr[k][:, j])) for tr in trials)
            if diff > allowed or any(y[0] != tr[k][0, j] for tr in trials):
                event_delta[k] = [diff, allowed]
        rows.append(dict(source=int(s), age=int(a), spread=spread, qerr=err, command=cmd,
                         events_outside=event_delta, ok=bool(cmd<=1e-6 and err<=spread+1e-6 and not event_delta)))
    return rows


@torch.inference_mode()
def run(root, dest):
    a = root/"Apool"
    seed = read(a/"spec.json")["seed"]
    collected = read(a/"collected.json")
    calibration = read(root/"calibration/finished.json")
    first = read(root/"B/restore.json")
    previous = first["seconds"]+calibration["seconds"]+collected["seconds"]
    budget = probe.Budget(1800-previous)
    groups = read(a/"states.json")
    code = {f.name:sha(f) for f in Path(__file__).parent.glob("*.py")}
    write_json(dest/"spec.json", dict(version="3.1.2", start=time.time(), seed=seed, actions=NAMES,
               audit=AUDIT_NAMES, limits=LIMITS, rates=RATES, code=code, source=groups,
               scoring="same progress window, 4/32 repeated", test="sealed", updates=0))
    env, actor = teacher(32*WIDTH, seed, False)
    freeze(actor, 303)
    device = env.p.q.device
    with np.load(a/"floor-0.npz") as d:
        static = {k:torch.as_tensor(d[k], device=device) for k in STATIC}
        originals = [{k:d[k] for k in d.files if k not in STATIC}]
    noise = probe.clouds(static["size"], seed+1)
    banks = {k:fetch(a/(k+".pt"), device) for k in GROUPS}
    combined = Snapshot.cat(banks.values())
    idx = np.arange(env.num_envs) % len(combined)
    source = np.concatenate([groups[k]["source"] for k in GROUPS])
    age = np.concatenate([groups[k]["age"] for k in GROUPS])
    trials = []
    for rep in range(2):
        print("validating pool", rep, flush=True)
        trial = simulate(env, actor, noise, source[idx], budget, age[idx], combined, idx, True)
        trials.append(trial)
        np.savez(dest/f"validation-{rep}.npz", **trial)
        with np.load(root/"A"/f"floor-{rep}.npz") as d:
            originals.append({k:d[k] for k in d.files if k not in STATIC})
        with np.load(root/"calibration"/f"direct-{rep}.npz") as d:
            direct = {k:d[k] for k in ("qpos", "prior_load", "height_m", "armor_impulse_Ns",
                       "chassis_hit_50hz", "dropped", "done", "tipped", "wrist_end_N")}
        originals.extend({k:v[:, i:i+128] for k,v in direct.items()} for i in range(0,512,128))
    print("Direct floor F controls", len(originals), flush=True)
    rows = validate(originals, trials, source[idx], age[idx])
    ok = sum(row["ok"] for row in rows)
    failed = set(idx[j] for j, row in enumerate(rows) if not row["ok"])
    selected, offset = {}, 0
    for name, required in zip(GROUPS, [32,32,8]):
        length = len(banks[name])
        # Filter on reproducibility alone, before trying any candidate action.
        use = [i for i in range(length) if i+offset not in failed][:required]
        selected[name] = {key:[values[i] for i in use] for key,values in groups[name].items()}
        if use:
            banks[name] = banks[name].select(torch.tensor(use, device=device))
        offset += length
    write_json(dest/"restore.json", dict(rows=rows, passed=ok, total=len(rows), states=len(combined),
               excluded=sorted(map(int,failed)), selected=selected,
               seconds=budget.elapsed()+previous, steps=first["steps"]+calibration["steps"]+
               collected["steps"]+budget.steps))
    print("A matched", ok, "of", len(rows), "selected", {k:len(v["age"]) for k,v in selected.items()}, flush=True)
    if [len(selected[k]["age"]) for k in GROUPS] != [32,32,8]:
        raise RuntimeError("A failed: insufficient verified snapshots")
    groups = selected
    orig0 = originals[0]
    del trials, direct, originals
    budget.check()
    budget = probe.Budget(5400)
    for name in GROUPS:
        size = len(banks[name])
        index = np.arange(env.num_envs)//WIDTH % size
        src = np.asarray(groups[name]["source"])[index]
        start = np.asarray(groups[name]["age"])[index]
        for rep in range(2):
            tag = f"{name}-{rep}"
            write_json(dest/"status.json", dict(version="3.1.2", stage="B", current=tag,
                       steps=budget.steps, seconds=budget.elapsed(), updates=0))
            print("B", tag, flush=True)
            trace = simulate(env, actor, noise, src, budget, start, banks[name], index)
            n = size*WIDTH
            suffix = {k:v[:, :n] for k,v in trace.items()}
            prefix = {k:orig0[k] if k in orig0 and k not in ("offset","gate","delta","saturated")
                      else np.broadcast_to(np.zeros((), dtype=v.dtype), (H, 128, *v.shape[2:]))
                      for k,v in suffix.items()}
            replay = probe.splice(prefix, suffix, src[:n], start[:n])
            del suffix, trace
            _, results = probe.score(dest, tag, replay, static, src[:n], start[:n])
            print(tag, "clean", [sum(row["clean_carry"] for row in results[j::WIDTH])
                                  for j in range(WIDTH)], flush=True)
            del replay
    decision = decide(dest, NAMES)
    write_json(dest/"status.json", dict(version="3.1.2", stage="B_complete", steps=budget.steps,
               seconds=budget.elapsed(), updates=0, eligible=decision["eligible"]))
    print("B complete, eligible:", decision["eligible"], flush=True)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    dest = root/sys.argv[2]
    dest.mkdir(exist_ok=False)
    try:
        run(root, dest)
    except Exception as exc:
        write_json(dest/"failed.json", dict(version="3.1.2", error=repr(exc), updates=0))
        raise
