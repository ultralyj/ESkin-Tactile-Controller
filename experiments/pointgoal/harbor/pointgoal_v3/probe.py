"""P1 v3.0. Paired training-only interventions on a frozen 303-F controller.

Time in logs is wall time. A step includes every slot, even after termination.
Replay arrays are time-major. Only [:steps[i], i] belongs to an episode.
"""
import argparse
import json
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

N, K, H, WINDOW = 128, 32, 1000, 100
# Target offsets as fractions of 10 mm inward travel and 50 mrad roll.
GRID = [(0., 0.), (.8, 0.), (-.8, 0.), (0., .8), (0., -.8),
        (.8, .8), (.8, -.8), (-.8, .8), (-.8, -.8)]
M = len(GRID)


def early_gate(obs):
    """Extra teacher gate during lowering, closing and lifting, [N,1]."""
    x = obs["context"]
    return x[:, :1].bool() & ~x[:, 4:5].bool() & ~obs["supported"].bool()


def paired_events(trace):
    a = trace["armor_impulse_Ns"]
    arms = a[:, :, :2] + a[:, :, 2:4]
    dual = (arms[..., 0] > 2e-5).all(2)
    support = dual & (arms[..., 1] > 0).all(2) & (trace["height_m"] > .05)
    return dual, support


def longest(mask):
    run = best = 0
    for value in mask:
        run = run + 1 if value else 0
        best = max(best, run)
    return best


def local_metrics(trace, starts):
    dual, support = paired_events(trace)
    result = []
    for i, start in enumerate(starts):
        end = min(int(trace["steps"][i]), start + WINDOW)
        use = slice(start, end), i
        d, s = dual[use], support[use]
        result.append(dict(
            frames=len(s), dual=longest(d), support=longest(s),
            supported_frames=int(s.sum()), lost=longest(~s) >= 5,
            dropped=bool(trace["dropped"][use].any()),
            wrist=bool((trace["wrist_end_N"][use] > 0).any()),
            chassis=bool(trace["chassis_hit_50hz"][use].any()),
            tipped=bool(trace["tipped"][use].any()),
            changed=int((trace["delta"][use] > 1e-6).sum()),
            gate=int(trace["gate"][use].sum()),
            initial_gate=bool(len(s) and trace["gate"][start, i])))
    return result


def improves(stage, base, alt, old, new):
    """Judge both the local event and new violations through first termination."""
    if not base["initial_gate"] or not alt["initial_gate"] or not alt["changed"]:
        return False
    for key in ("wrist", "chassis", "tipped", "dropped"):
        if (alt[key] and not base[key]) or (new[key] and not old[key]):
            return False
    if any(new[key] and not old[key] for key in ("landed", "regrasp")):
        return False
    if old["success"] and not new["success"]:
        return False
    if old["clean_carry"]:
        return False
    if new["clean_carry"]:
        return True
    if stage == "pre":
        # 100 ms stable coupling or new bilateral load, without losing load.
        return ((base["dual"] < 5 <= alt["dual"] and alt["support"] >= base["support"])
                or base["support"] < 5 <= alt["support"])
    # Avoid a sustained loss or gain at least 0.5 s uninterrupted support.
    return ((base["lost"] and not alt["lost"] and alt["support"] >= 5)
            or alt["support"] >= base["support"] + 25)


def compare(runs):
    rows = []
    for index in range(2*K):
        stage = "pre" if index < K else "loaded"
        start = index*M
        wins, clean = [], []
        for j in range(1, M):
            if all(improves(stage, local[start], local[start+j], scores[start],
                            scores[start+j]) for local, scores in runs):
                wins.append(j)
                if all(scores[start+j]["clean_carry"] for _, scores in runs):
                    clean.append(j)
        rows.append(dict(index=index, stage=stage, repeat_wins=wins, clean_rescues=clean))
    return rows


def check_restore(originals, checks, source, age):
    """Both restored F copies must fit the direct repeats' 1 s noise envelope."""
    direct, other = originals
    reports = []
    event_keys = ("early", "prior_load", "dropped", "chassis_hit_50hz", "tipped", "done",
                  "dual", "supported", "wrist")
    for trace in (*originals, *checks):
        trace["dual"], trace["supported"] = paired_events(trace)
        trace["wrist"] = trace["wrist_end_N"] > 0
    for i, (col, start) in enumerate(zip(source, age)):
        # Restored branches are interleaved by candidate, j=0 is F.
        slot = i*M
        t = slice(start, start+50), col
        target = direct["qpos"][t]
        envelope = float(np.abs(target - other["qpos"][t]).max())
        err = max(float(np.abs(target-r["qpos"][:, slot]).max()) for r in checks)
        command = max(float(np.abs(direct["applied_action_50hz"][start, col] -
                                   r["applied_action_50hz"][0, slot]).max()) for r in checks)
        events = all(r[k][0, slot] == direct[k][start, col]
                     for r in checks for k in event_keys)
        reports.append(dict(command_error=command, events_match=bool(events),
                            direct_qpos_spread=envelope, restored_qpos_error=err,
                            ok=bool(command <= 1e-6 and events and err <= envelope + 1e-6)))
    return reports


def splice(prefix, suffix, source, age):
    """Rejoin original prefix before scoring. Preserve early violations and time."""
    result = {}
    for key, frames in suffix.items():
        merged = np.empty((H, len(source), *frames.shape[2:]), dtype=frames.dtype)
        for i, (col, start) in enumerate(zip(source, age)):
            merged[:start, i] = prefix[key][:start, col]
            merged[start:, i] = frames[:H-start, i]
        result[key] = merged
    return result


class Budget:
    def __init__(self, seconds):
        self.start = time.monotonic()
        self.seconds = seconds
        self.steps = 0

    def elapsed(self):
        return time.monotonic() - self.start

    def check(self):
        if self.elapsed() >= self.seconds - 3:
            raise TimeoutError("P1 budget exhausted")


def clouds(size, seed):
    from tacdex.objects import sample_surface

    rng = torch.Generator(device=size.device).manual_seed(seed)
    values = size.new_empty((H+1, len(size), 128, 3))
    for t in range(H+1):
        values[t] = sample_surface("box", size, generator=rng)
    return values


def capture(bank, obs, active, touched, saved, picks, t):
    # Lowering halfway precedes scheduled closing. Exclude previously touched arms.
    pre = early_gate(obs)[:, 0] & (obs["context"][:, 1] >= .5) & ~touched
    for phase, yes in (("pre", pre), ("loaded", obs["supported"][:, 0].bool())):
        if len(picks[phase]) >= K or t > H-WINDOW:
            continue
        ids = (yes & active & ~saved[phase]).nonzero().flatten()[:K-len(picks[phase])]
        if len(ids):
            saved[phase][ids] = True
            group = bank.save(ids)
            for j, col in enumerate(ids.tolist()):
                picks[phase].append((col, t, group, j))


@torch.inference_mode()
def rollout(env, actor, surface, source, budget, *, cases, seed, starts=None,
            snapshot=None, picks=None, count=H, static=None):
    from harbor.teacher22.edge_control import Control
    from .bank import Bank

    device = env.device
    p = env.p
    c = Control(env, actor, "F")
    bank = Bank(env, c)
    n = env.num_envs
    src = torch.as_tensor(source, dtype=torch.long, device=device)
    branch = starts is not None
    start = torch.as_tensor(starts, device=device) if branch else torch.zeros_like(src)
    pre = env.ids < K*M
    raw = torch.atanh(p.q.new_tensor(GRID))[env.ids % M]
    if not branch:
        raw.zero_()
    active = torch.ones(n, device=device, dtype=torch.bool)
    touched = ~active
    saved = {k: torch.zeros_like(active) for k in ("pre", "loaded")}
    if snapshot is not None:
        env.get_observations()
        obs = bank.restore(snapshot, env.ids, env.ids // M)
        if not torch.equal(env.episode_length_buf, start):
            raise RuntimeError("Branch age mismatch")
    else:
        env.rng.manual_seed(seed)
        env.reset(env.ids, tuple(x[src] for x in cases))
        if static is not None:
            env.template.copy_(static["scoring_points"][src])
            env._set_goal(env.ids, static["target_world"][src], cases[3][src], cases[4][src])

    def sample(kind, size, count=128, generator=None):
        if kind != "box" or count != 128 or len(size) != n:
            raise RuntimeError("Unexpected sensor sampling call")
        return surface[env.episode_length_buf.clamp_max(H), src]

    def pose():
        return torch.cat((p.pos[:, p.box], p.rot[:, p.box].flatten(1)), 1)

    trace = {}
    invalid = torch.zeros_like(active)
    with patch("tacdex.env.sample_surface", sample):
        obs = env.get_observations()
        if static is None:
            static = dict(initial_error_m=env._error(env.ids)[0], initial_pose=pose(),
                          initial_qpos=p.q.clone(), size=cases[0], start=cases[1], yaw=cases[2],
                          goal=cases[3], rotation=cases[4], scoring_points=env.template.clone(),
                          target_world=env.target_world.clone(), scoring_goal=env.score_world.clone())
        for t in range(count):
            if t % 25 == 0:
                budget.check()
            if picks is not None:
                capture(bank, obs, active, touched, saved, picks, t)
            c.features(obs)
            early = early_gate(obs)[:, 0]
            loaded = c.gate[:, 0]
            if branch:
                offset = env.episode_length_buf - start
                gate = torch.where(pre, early, loaded)
                c.gate = (gate & (offset >= 0) & (offset < WINDOW))[:, None]
            action = c.act(obs, raw)
            obs, _, done, extra = env.step(action)
            m = extra["metrics"]
            error, delta = c.after(m["applied_action"], done)
            invalid |= active & (p.history_t.bool() | ~torch.isfinite(p.q).all(1)
                                 | ~torch.isfinite(action).all(1) | ~torch.isfinite(m["error_m"])
                                 | ~(error <= 1e-6))
            a = p.armor.tensor
            touched |= ((a[:, :2, 0] + a[:, 2:4, 0]) > 2e-5).any(1)
            frame = dict(qpos=p.q, ctrl=p.ctrl, targets=p.targets, applied_action_50hz=m["applied_action"],
                         box_pose_50hz=pose(), armor_impulse_Ns=a, error_m=m["error_m"],
                         height_m=m["height_m"], chassis_hit_50hz=m["chassis_hit"].bool(),
                         wrist_end_N=m["wrist_end_N"], dropped=m["dropped"], tipped=m["tipped"],
                         gate=c.gate[:, 0], early=early, prior_load=loaded, done=done,
                         offset=c.state, delta=delta, saturated=c.saturated)
            for k, v in frame.items():
                if t == 0:
                    trace[k] = v.new_empty((count, *v.shape))
                trace[k][t].copy_(v)
            active &= ~done
            budget.steps += n
            if t % 250 == 249:
                print("frame", t+1, n, "elapsed", round(budget.elapsed(), 1), flush=True)
    if invalid.any() or (count == H and active.any()):
        raise RuntimeError("Invalid physics, motion guard or missing terminal")
    return {k: v.cpu().numpy() for k, v in trace.items()}, static


def score(root, tag, trace, static, source, starts=None):
    from harbor.pointgoal.core import write_json
    from harbor.pointgoal.evaluation import _score

    data = {k: v.cpu().numpy()[source] for k, v in static.items()}
    data.update(trace)
    data["steps"] = trace["done"].argmax(0) + 1
    if not trace["done"].any(0).all():
        raise RuntimeError("Missing terminal")
    tasks = ["Air"] * len(source)
    rows = _score(data, tasks, "box")
    np.savez(root/(tag+".npz"), **data, source=source, task=np.asarray(tasks),
             branch_frame=starts if starts is not None else np.full(len(source), -1))
    write_json(root/(tag+".json"), rows)
    if starts is not None:
        local = local_metrics(data, starts)
        write_json(root/(tag+"-local.json"), local)
        return local, rows


def collect(root, seed, budget):
    from harbor.pointgoal.environment import _sample_cases
    from harbor.teacher22.edge_control import teacher, freeze
    from .bank import Snapshot

    env, actor = teacher(N, seed, False)
    freeze(actor, 303)
    groups = []
    selected = {"pre": [], "loaded": []}
    while any(len(rows) < K for rows in selected.values()):
        budget.check()
        b = len(groups)
        s = seed + 100*b
        rng = torch.Generator(device=env.device).manual_seed(s)
        cases = _sample_cases(torch.ones_like(env.ids), "box", rng, "train")
        noise = clouds(cases[0], s+1)
        picks = {"pre": [], "loaded": []}
        traces = []
        for r in range(2):
            print("collect", b, r, flush=True)
            trace, static = rollout(env, actor, noise, np.arange(N), budget, cases=cases,
                                    seed=s+2, picks=picks if r == 0 else None)
            score(root, f"floor-{b}-{r}", trace, static, np.arange(N))
            traces.append(trace)
        for phase in selected:
            for col, t, snap, row in picks[phase][:K-len(selected[phase])]:
                selected[phase].append((col + b*N, t, snap.select(env.ids[row:row+1])))
        groups.append((cases, noise, static, traces))
        print("collected", {k: len(v) for k, v in selected.items()}, flush=True)
        if len(groups) >= 4 and any(len(v) < K for v in selected.values()):
            raise RuntimeError("Insufficient training starts after four independent batches")
    choices = selected["pre"] + selected["loaded"]
    source, age, snapshots = zip(*choices)
    bank = Snapshot.cat(snapshots)
    cases = tuple(torch.cat(items) for items in zip(*(g[0] for g in groups)))
    noise = torch.cat([g[1] for g in groups], 1) if len(groups) > 1 else groups[0][1]
    static = {k: torch.cat([g[2][k] for g in groups]) for k in groups[0][2]}
    origins = [{k: np.concatenate([g[3][r][k] for g in groups], axis=1)
                for k in groups[0][3][r]} for r in range(2)]
    torch.cuda.synchronize()
    return bank, np.array(source), np.array(age), cases, noise, static, origins


def run(root, seed, budget):
    from harbor.pointgoal.core import write_json, sha
    from harbor.teacher22.edge_control import teacher, freeze, WEIGHTS

    spec = dict(version="3.0.0", seed=seed, weights=WEIGHTS["303"], grid=GRID,
                count=K, horizon=H, window=WINDOW, batch=N, budget_s=budget.seconds,
                device=torch.cuda.get_device_name(), source_hash=sha(Path(__file__)),
                bank_hash=sha(Path(__file__).with_name("bank.py")))
    write_json(root/"spec.json", spec)
    bank, source, age, cases, noise, static, origins = collect(root, seed, budget)
    meta = dict(source=source.tolist(), age=age.tolist(), starts=len(cases[0]),
                elapsed=budget.elapsed(), steps=budget.steps)
    write_json(root/"states.json", meta)
    torch.save(bank.data, root/"states.pt")
    budget.check()
    env, actor = teacher(2*K*M, seed, False)
    freeze(actor, 303)
    src = np.repeat(source, M)
    starts = np.repeat(age, M)
    kw = dict(cases=cases, seed=seed+2, starts=starts, static=static)
    checks = []
    for r in range(2):
        print("restore check", r, flush=True)
        check, _ = rollout(env, actor, noise, src, budget, count=50, snapshot=bank, **kw)
        np.savez(root/f"restore-{r}.npz", **check)
        checks.append(check)
    reports = check_restore(origins, checks, source, age)
    write_json(root/"restore.json", reports)
    trusted = all(r["ok"] for r in reports)
    print("trusted", trusted, "passed", sum(r["ok"] for r in reports), flush=True)
    results = []
    for r in range(2):
        print("paired search", r, "from", "snapshot" if trusted else "floor", flush=True)
        trace, _ = rollout(env, actor, noise, src, budget, snapshot=bank if trusted else None,
                           count=H-int(age.min()) if trusted else H, **kw)
        if trusted:
            trace = splice(origins[0], trace, src, starts)
        results.append(score(root, f"search-{r}", trace, static, src, starts))
        del trace
    pairs = compare(results)
    for i, row in enumerate(pairs):
        row.update(source=int(source[i]), age=int(age[i]))
    write_json(root/"paired.json", pairs)
    summary = {}
    for stage in ("pre", "loaded"):
        selected = [r for r in pairs if r["stage"] == stage]
        wins = sum(bool(r["repeat_wins"]) for r in selected)
        summary[stage] = dict(states=len(selected), improved=wins, passed=wins >= 4,
                              clean_rescued=sum(bool(r["clean_rescues"]) for r in selected))
    return dict(status="complete", starts=len(cases[0]), restore_ok=trusted,
                restore_passed=sum(r["ok"] for r in reports), phases=summary, updates=0,
                source="bank" if trusted else "ground_replay")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, default=321303)
    parser.add_argument("--seconds", type=float, default=3600)
    args = parser.parse_args()
    if not 3 < args.seconds <= 3600:
        parser.error("expected 3 < seconds <= 3600")
    budget = Budget(args.seconds)
    from harbor.pointgoal.core import write_json
    args.root.mkdir(parents=True, exist_ok=False)
    try:
        out = run(args.root, args.seed, budget)
    except Exception as exc:
        write_json(args.root/"finished.json", dict(status="failed", error=repr(exc),
                   elapsed=budget.elapsed(), steps=budget.steps, updates=0))
        raise
    out.update(elapsed=budget.elapsed(), steps=budget.steps)
    write_json(args.root/"finished.json", out)
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
