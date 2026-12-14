"""3.3.0. Early support decisions, paired full-horizon arm interventions and holdout replay."""
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from harbor.pointgoal.core import load, read, sha, write_json
from harbor.pointgoal.environment import _sample_cases
from harbor.pointgoal.evaluation import _score
from harbor.pointgoal_v3.bank import Bank, Snapshot
from harbor.pointgoal_v3.probe import clouds, paired_events, splice
from harbor.teacher22.edge_control import WEIGHTS, freeze, teacher
from harbor.teacher_review_v31.decision import EVENTS, _loss
from .policy import Control32, ACTIONS, AUDIT_NAMES


N, H, WIDTH = 512, 1000, len(ACTIONS)
VERSION = "3.3.0"
LOOKBACK = 75  # 1.50 s at 50 Hz
TOL = 1e-6


def _save(path, values):
    tmp = path.with_suffix(".part")
    torch.save(values, tmp)
    tmp.replace(path)


def _model(n, seed):
    env, actor = teacher(n, seed, False)
    freeze(actor, 303)
    return env, actor


class Collector:
    """First ready observation and a 75–79 step lookback before contact loss."""
    def __init__(self, env):
        self.ids = env.ids
        self.seen = torch.zeros_like(env.ids, dtype=torch.bool)
        self.gap = torch.zeros_like(env.ids)
        self.lost = torch.zeros_like(self.seen)
        self.first, self.late, self.ring = [], [], {}

    def capture(self, t, bank, c, active, old):
        ready = c.ready_mask & active
        idx = self.ids[ready & ~self.seen]
        if len(idx) and t <= H-50:
            self.first.append((idx, t, bank.save(idx), old[idx], c.history[idx]))
        self.seen |= ready
        a = c.env.p.armor.tensor
        dual = ((a[:, :2, 0]+a[:, 2:4, 0]) > 2e-5).all(1)
        self.gap = torch.where(active & self.seen & ~dual, self.gap+1, 0)
        lost = (self.gap == 5) & ~self.lost
        self.lost |= lost
        # Before action t, just observed transition t-1. Loss began at t-5.
        at = ((t-5-LOOKBACK)//5)*5
        if at in self.ring:
            src, snap, history, features = self.ring[at]
            rows = self.ids[:len(src)][lost[src]]
            if len(rows):
                self.late.append((src[rows], at, snap.select(rows), history[rows], features[rows]))
        if t % 5 == 0:
            # Save only eligible lanes. First-ready states already have their own snapshot.
            src = self.ids[ready & ~self.lost]
            if len(src):
                self.ring[t] = (src, bank.save(src), old[src], c.history[src])
            self.ring.pop(t-LOOKBACK-10, None)

    def finish(self, rows):
        self.ring.clear()
        states, snapshots, histories, features = [], [], [], []
        recorded = set()
        for kind, group in (("loaded", self.first), ("late", self.late)):
            for ids, age, snap, before, after in group:
                keep = []
                for j, src in enumerate(ids.tolist()):
                    if (src, age) in recorded or (kind == "late" and not rows[src]["dropped"]):
                        continue
                    recorded.add((src, age))
                    stage = "stable" if rows[src]["clean_carry"] else kind
                    states.append(dict(source=src, age=age, stage=stage))
                    keep.append(j)
                if keep:
                    ix = self.ids.new_tensor(keep)
                    snapshots.append(snap.select(ix))
                    histories.append(before[ix])
                    features.append(after[ix])
        if not states:
            raise RuntimeError("No ready Air states")
        return states, Snapshot.cat(snapshots), torch.cat(histories), torch.cat(features)


def _start(env, seed, cases):
    p = env.p
    env.rng.manual_seed(seed+2)
    env.reset(env.ids, cases)
    return dict(size=cases[0], start=cases[1], yaw=cases[2], goal=cases[3], rotation=cases[4],
                initial_error_m=env._error(env.ids)[0], initial_qpos=p.q.clone(),
                initial_pose=torch.cat((p.pos[:, p.box], p.rot[:, p.box].flatten(1)), 1),
                scoring_points=env.template.clone(), scoring_goal=env.score_world.clone(),
                target_world=env.target_world.clone())


@torch.inference_mode()
def _roll(env, actor, noise, check, *, collector=None, saved=None, choose=None, verify=False):
    p, ids = env.p, env.ids
    c = Control32(env, actor)
    bank = Bank(env, c)
    if saved is None:
        src = ids
        count = H
    else:
        snap, history, features, index, src, age = saved
        bank.restore(snap, ids, index)
        c.history = history[index]
        if not torch.equal(env.episode_length_buf, age):
            raise RuntimeError("Wrong snapshot age")
        count = 50 if verify else H-int(age.min())

    def sample(kind, size, count=128, generator=None):
        if kind != "box" or count != 128 or len(size) != len(ids):
            raise RuntimeError("Unexpected point-cloud request")
        return noise[env.episode_length_buf.clamp_max(H), src]

    trace = {}
    active = torch.ones_like(ids, dtype=torch.bool)
    bad = ~active
    with patch("tacdex.env.sample_surface", sample):
        obs = env.get_observations()
        for t in range(count):
            if t % 25 == 0:
                check()
            old = c.history
            c.features(obs)
            if t == 0 and saved is not None:
                if not c.ready_mask.all() or not torch.allclose(c.history, features[index], rtol=0, atol=TOL):
                    raise RuntimeError("Restored history/decision eligibility mismatch")
            if collector is not None:
                collector.capture(t, bank, c, active, old)
            loaded = c.loaded.clone()
            choices = choose(c, obs, t) if choose is not None else None
            cmd = c.act(obs, choices)
            obs, _, done, extra = env.step(cmd)
            m = extra["metrics"]
            error, delta = c.after(m["applied_action"], done)
            bad |= active & (p.history_t.bool() | ~(error <= TOL) | ~(c.rate_error <= TOL)
                             | ~torch.isfinite(p.q).all(1) | ~torch.isfinite(m["error_m"])
                             | ~torch.isfinite(c.audit).all(1) | ~torch.isfinite(cmd).all(1)
                             | ~torch.isfinite(c.history).all((1, 2)))
            frame = dict(qpos=p.q, applied_action_50hz=m["applied_action"],
                         box_pose_50hz=torch.cat((p.pos[:, p.box], p.rot[:, p.box].flatten(1)), 1),
                         error_m=m["error_m"], height_m=m["height_m"], armor_impulse_Ns=p.armor.tensor,
                         chassis_hit_50hz=m["chassis_hit"].bool(), wrist_end_N=m["wrist_end_N"],
                         dropped=m["dropped"], tipped=m["tipped"], prior_load=loaded, done=done,
                         audit=c.audit, delta=delta, gate=c.gate[:, 0], ready=c.ready_mask,
                         choice=c.choice, ctrl=p.ctrl)
            for key, value in frame.items():
                if not t:
                    trace[key] = value.new_empty((count, *value.shape))
                trace[key][t].copy_(value)
            active &= ~done
            if t == 0 or t % 25 == 24 or t == count-1:
                if bad.any():
                    raise RuntimeError(f"Physics or audit error on frame {t}: {ids[bad][:16].tolist()}")
                if not verify and not active.any():
                    # Keep padding defined, the scorer always truncates at the first terminal.
                    for value in trace.values():
                        if t+1 < count:
                            value[t+1:] = value[t]
                    break
    if not verify and active.any():
        raise RuntimeError("Missing terminal")
    return {k: v.cpu().numpy() for k, v in trace.items()}, len(ids)*(t+1)


def _audit(trace, starts, ends):
    a = trace["audit"]
    if a.shape[-1] != len(AUDIT_NAMES) or a.shape[-1] != 25:
        raise RuntimeError("Unexpected control audit layout")
    t = np.arange(len(a))[:, None]
    live = (t >= starts) & (t < ends)
    yaw = np.abs(a[..., 7]-a[..., 9]) > TOL
    wheel = np.abs(a[..., 10:12]-a[..., 12:14]).max(2) > TOL
    arm = np.abs(a[..., 14]) > TOL
    arm_request = np.abs(a[..., 24]) > TOL
    invalid = ((np.abs(a[..., 15:18]).max(2) > TOL)
               | (np.abs(a[..., 6]-a[..., 8]) > TOL)
               | (np.abs(a[..., 2]-a[..., 0]) > TOL)
               | ((a[..., 23] < .5) & (yaw | wheel))
               | ((a[..., 22] < .5) & (arm | arm_request))
               | ~np.isfinite(a).all(2))
    if (invalid & live).any():
        raise RuntimeError("Intervention affected a protected or unauthorized channel")
    change = ((np.abs(a[..., 3]-a[..., 1]) > TOL) | arm_request) & live
    return np.stack([change.sum(0), (yaw & live).sum(0), (wheel & live).sum(0),
                     ((arm | (yaw & wheel)) & live).sum(0), (arm & live).sum(0)], 1)


def _score_save(path, trace, static, src, ages):
    if not trace["done"].any(0).all():
        raise RuntimeError("Incomplete replay")
    end = trace["done"].argmax(0)+1
    counts = _audit(trace, ages, end)
    data = {k: v.cpu().numpy()[src] for k, v in static.items()}
    data.update(trace, steps=end, source=src, branch_frame=ages, task=np.full(len(src), "Air"))
    scores = _score(data, data["task"], "box")
    dual, support = paired_events(trace)
    for i, row in enumerate(scores):
        loss, bound = _loss(dual[:end[i], i], support[:end[i], i])
        raw, yaw, wheels, changed, arm = map(int, counts[i])
        row.update(source=int(src[i]), age=int(ages[i]), requested=raw, yaw_changed=yaw,
                   wheels_changed=wheels, arm_changed=arm, changed=changed, loss=loss, loss_bound=bound)
    np.savez(path.with_suffix(".npz"), **data)
    write_json(path.with_suffix(".json"), scores)
    return scores


def _verify(originals, repeated, states):
    """Discard out-of-envelope replays before any intervention is evaluated."""
    from harbor.teacher_review_v31.experiment import validate

    sources = np.asarray([r["source"] for r in states])
    ages = np.asarray([r["age"] for r in states])
    reports = validate(originals, repeated, sources, ages)
    for row, state in zip(reports, states):
        row["stage"] = state["stage"]
        if row["command"] > TOL:
            raise RuntimeError(f"Restored F action mismatch {row}")
    return reports


@torch.inference_mode()
def collect(root, seed, check):
    """Build a new 512-scene pool and keep only reproducible decision points."""
    started = time.monotonic()
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if (root/"spec.json").exists():
        raise FileExistsError(root)
    check()
    write_json(root/"spec.json", dict(version=VERSION, seed=seed, n=N, weights=WEIGHTS["303"],
               policy=sha(Path(__file__).with_name("policy.py")), module=sha(Path(__file__)),
               actions=ACTIONS, audit=AUDIT_NAMES, sample_seed=seed+1, reset_seed=seed+2,
               lookback_frames=LOOKBACK, split="train"))
    env, actor = _model(N, seed)
    rng = torch.Generator(device=env.device).manual_seed(seed)
    cases = _sample_cases(torch.ones_like(env.ids), "box", rng, "train")
    noise = clouds(cases[0], seed+1)
    originals, steps = [], 0
    collector = Collector(env)
    for rep in range(3):
        print("F ground", root.name, rep, flush=True)
        static = _start(env, seed, cases)
        trace, cost = _roll(env, actor, noise, check, collector=collector if not rep else None)
        steps += cost
        rows = _score_save(root/f"floor-{rep}", trace, static, np.arange(N), np.zeros(N, int))
        if any(row["changed"] for row in rows):
            raise RuntimeError("Unexpected F action change")
        if not rep:
            states, snap, history, features = collector.finish(rows)
            del collector
            _save(root/"static.pt", static)
        originals.append(trace)
    print("Validating", len(states), "states", flush=True)
    reports = []
    for at in range(0, len(states), N):
        selected = states[at:at+N]
        idx = at + env.ids % len(selected)
        src = env.ids.new_tensor([s["source"] for s in states])[idx]
        age = env.ids.new_tensor([s["age"] for s in states])[idx]
        repeats = []
        for rep in range(2):
            tr, cost = _roll(env, actor, noise, check, saved=(snap, history, features, idx, src, age),
                             verify=True)
            steps += cost
            repeats.append({k: v[:, :len(selected)] for k, v in tr.items()})
            np.savez(root/f"restore-{at}-{rep}.npz", **repeats[-1])
        reports.extend(_verify(originals, repeats, selected))
    keep = [j for j, row in enumerate(reports) if row["ok"]]
    write_json(root/"restore.json", dict(rows=reports, total=len(states), passed=len(keep)))
    if not keep:
        raise RuntimeError("No reproducible decision states")
    index = env.ids.new_tensor(keep)
    verified = [dict(states[j], index=i) for i, j in enumerate(keep)]
    _save(root/"bank.pt", snap.select(index).data)
    _save(root/"history.pt", history[index])
    _save(root/"features.pt", features[index])
    write_json(root/"states.json", verified)
    groups = {k: sum(s["stage"] == k for s in verified) for k in ("loaded", "late", "stable")}
    report = dict(version=VERSION, seed=seed, groups=groups, starts=N, total=len(states),
                  passed=len(keep), steps=steps, seconds=time.monotonic()-started, updates=0)
    write_json(root/"collected.json", report)
    print("Collection", report, flush=True)
    return report


class Replay:
    """Keep worlds and fixed point-cloud streams resident across search batches."""
    def __init__(self, root, n):
        spec = read(root/"spec.json")
        seed = spec["seed"]
        if spec["weights"] != WEIGHTS["303"] or spec["policy"] != sha(Path(__file__).with_name("policy.py")):
            raise ValueError("Controller mismatch")
        self.env, self.actor = _model(n, seed)
        device = self.env.p.q.device

        def get(name):
            return torch.load(root/(name+".pt"), map_location=device, weights_only=True)

        self.static = load(root/"static.pt")
        self.noise = clouds(self.static["size"].to(device), spec["sample_seed"])
        self.snap = Snapshot(get("bank"))
        self.history = get("history")
        self.features = get("features")
        self.rows = read(root/"states.json")
        with np.load(root/"floor-0.npz") as d:
            self.prefix = {k: d[k] for k in d.files
                           if k not in self.static and k not in ("task", "steps", "source", "branch_frame")}

    def play(self, ids, choose, dest, check):
        # Search may pad end-of-pool blocks with extra F slots. Never count these as data.
        n = len(ids)
        src = np.array([self.rows[i]["source"] for i in ids], dtype=np.int64)
        age = np.array([self.rows[i]["age"] for i in ids], dtype=np.int64)
        mapping = tuple(self.env.ids.new_tensor(np.resize(x, self.env.num_envs)) for x in (ids, src, age))
        data, steps = _roll(self.env, self.actor, self.noise, check,
                            saved=(self.snap, self.history, self.features, *mapping), choose=choose)
        trace = splice(self.prefix, {k: v[:, :n] for k, v in data.items()}, src, age)
        del data
        return _score_save(dest, trace, self.static, src, age), steps


@torch.inference_mode()
def evaluate(root, indices, choose, dest, check):
    """Replay one or more policies on repeated indices. choose(c, obs, t) sees the new history."""
    check()
    ids = list(map(int, indices))
    if not 1 <= len(ids) <= N:
        raise ValueError("Expected 1–512 indices")
    replay = Replay(Path(root), len(ids))
    if min(ids) < 0 or max(ids) >= len(replay.rows):
        raise IndexError("Invalid panel indices")
    dest = Path(dest)
    dest.parent.mkdir(exist_ok=True, parents=True)
    scores, steps = replay.play(ids, choose, dest, check)
    write_json(dest.with_suffix(".cost.json"), dict(steps=steps, indices=ids))
    return scores


def paired(states, repeats, blocked):
    """Require two paired gains with executed arm or chassis changes on both repeats."""
    if len(repeats) != 2 or any(len(rows) != len(states)*WIDTH for rows in repeats):
        raise ValueError("Unpaired replay")
    output = []
    for j, state in enumerate(states):
        f0 = j*WIDTH
        variants = []
        for a in range(WIDTH):
            comparisons = []
            for rows in repeats:
                f, y = rows[f0], rows[f0+a]
                if any(z[k] != state[k] for z in (f, y) for k in ("source", "age")):
                    raise ValueError("Wrong replay source or branch time")
                if f["changed"] or f["requested"]:
                    raise RuntimeError("F command changed")
                added = [k for k in EVENTS if y[k] and not f[k]]
                if "tipped" in added and y["changed"]:
                    blocked.add(a)
                ok = bool(not added and y["changed"] > 0 and y["clean_carry"]
                          and not f["clean_carry"] and not f["success"] and state["stage"] != "stable")
                comparisons.append(dict(added=added, changed=y["changed"], requested=y["requested"],
                                        yaw_changed=y["yaw_changed"], wheels_changed=y["wheels_changed"],
                                        arm_changed=y["arm_changed"],
                                        clean=y["clean_carry"], hit=y["success"], f_clean=f["clean_carry"],
                                        lost=f["clean_carry"] and not y["clean_carry"],
                                        delay=None if f["loss"] is None or y["loss_bound"] is None
                                        else y["loss_bound"]-f["loss"], win=ok))
            variants.append(dict(action=a, repeats=comparisons, repeated=all(r["win"] for r in comparisons)))
        output.append(dict(state, actions=variants))
    return output


def targets(pairs, blocked):
    for row in pairs:
        wins = [a["action"] for a in row["actions"] if a["repeated"] and a["action"] not in blocked]
        row.update(positives=wins, label=wins[0] if wins else 0)
    return sorted({row["source"] for row in pairs if row["label"]})


@torch.inference_mode()
def search(root, check, blocked=None):
    started = time.monotonic()
    root = Path(root)
    dest = root/"search"
    dest.mkdir(exist_ok=False)
    check()
    replay = Replay(root, N)
    blockfile = root.parent/"blocked.json"
    if blocked is None:
        blocked = read(blockfile) if blockfile.exists() else []
    blocked = set(blocked)
    if not blocked <= set(range(1, WIDTH)):
        raise ValueError("Invalid action blocklist")
    pairs, steps = [], 0
    width = N//WIDTH
    # Group similar remaining horizons to avoid stepping terminal slots unnecessarily.
    order = sorted(range(len(replay.rows)), key=lambda i: replay.rows[i]["age"])
    for start in range(0, len(replay.rows), width):
        indices = order[start:start+width]
        states = [replay.rows[i] for i in indices]
        ids = np.repeat(indices, WIDTH)
        choices = replay.env.ids % WIDTH
        choices[len(ids):] = 0
        for a in blocked:
            choices.masked_fill_(choices == a, 0)

        def choose(c, obs, t):
            return choices if t == 0 else None

        repeats = []
        for rep in range(2):
            print("P1 search", root.name, start, len(states), rep, "blocked", sorted(blocked), flush=True)
            scores, cost = replay.play(ids, choose, dest/f"batch-{start}-{rep}", check)
            steps += cost
            repeats.append(scores)
        pairs.extend(paired(states, repeats, blocked))
        pairs.sort(key=lambda row: row["index"])
        positive = targets(pairs, blocked)
        write_json(root/"pairs.json", pairs)
        write_json(root/"search-progress.json", dict(blocked=sorted(blocked), steps=steps,
                   states=len(pairs), positive_sources=positive, seconds=time.monotonic()-started))
        print("P1 verified", len(pairs), "unique positive scenes", len(positive), flush=True)
    _save(root/"labels.pt", torch.tensor([r["label"] for r in pairs], dtype=torch.long))
    decision = dict(version=VERSION, states=len(pairs), steps=steps, blocked=sorted(blocked),
                    seconds=time.monotonic()-started, positive_sources=positive,
                    n_positive=len(positive), updates=0)
    write_json(root/"search.json", decision)
    return decision
