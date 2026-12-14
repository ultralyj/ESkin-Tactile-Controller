"""v3.3.0. Supervised selection, independent checks, then on-policy training.

All model inputs are the 20 most recent observations from Control32. The
scenario and event labels below are used for sampling and reporting only.
"""
import gc
import json
import random
from collections import Counter, deque
from pathlib import Path
from time import monotonic

import torch
from torch.nn import functional as F


VERSION = "3.3.0"
SEED = 3312303
N, H = 256, 24
THRESHOLD = .85
HOLDOUT = {"loaded": 32, "late": 32, "stable": 32}
EVENTS = ("wrist", "chassis", "tipped")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(path)


def save(path, obj):
    pending = path.with_suffix(".part")
    torch.save(obj, pending)
    pending.replace(path)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def _mask(logits, allowed):
    ok = torch.as_tensor(allowed, dtype=torch.bool, device=logits.device)
    return logits.masked_fill(~ok, -1e9)


def choose(logits, allowed, threshold=THRESHOLD):
    """Deterministic deployment. An uncertain or unavailable action defaults to F."""
    probs = _mask(logits, allowed).softmax(-1)
    confidence, action = probs.max(-1)
    return torch.where(confidence >= threshold, action, 0)


def batches(root):
    return sorted(p.parent for p in root.glob("batch[0-9]*/search.json"))


def dataset(root):
    """One source ID per original scene, shared by all of its branches."""
    blocked = set(read(root/"blocked.json"))
    if not blocked <= set(range(1, 6)):
        raise ValueError("Invalid action blocklist")
    allowed = [i not in blocked for i in range(6)]
    histories, labels, sources, stable = [], [], [], []
    used = set()
    for folder in batches(root):
        seed = int(read(folder/"spec.json")["seed"])
        if seed in used:
            raise ValueError("Repeated seed in the training pools")
        used.add(seed)
        features = load(folder/"features.pt")
        pairs = read(folder/"pairs.json")
        states = read(folder/"states.json")
        if features.shape != (len(states), 20, 16) or not torch.isfinite(features).all():
            raise ValueError(f"Bad training history in {folder}")
        histories.append(features)
        for i, (state, p) in enumerate(zip(states, pairs, strict=True)):
            if any(p[k] != state[k] for k in ("source", "stage", "age")) or p["index"] != i:
                raise ValueError("Supervision and history misaligned")
            is_stable = state["stage"] == "stable"
            valid = [j for j in p["positives"] if j not in blocked]
            if any(j not in range(1, 6) for j in valid):
                raise ValueError("Invalid action label")
            target = 0 if is_stable or not valid else valid[0]
            labels.append(target)
            stable.append(is_stable)
            sources.append((seed, int(p["source"])))
    if not histories:
        raise ValueError("No completed training batches")
    distinct = sorted({s for s, y in zip(sources, labels) if y > 0})
    info = dict(pools=sorted(used), n_sources=len(set(sources)), positive_sources=distinct,
                n_positive=len(distinct), rows=len(labels), stable=sum(stable), allowed=allowed,
                counts=torch.bincount(torch.tensor(labels), minlength=6).tolist())
    return torch.cat(histories), torch.tensor(labels), torch.tensor(stable), info


def _weights(target, stable):
    """Reserve loss mass for preserving clean carries, even when they are rare."""
    positive = target > 0
    count = int(positive.sum())
    if count == 0 or count == len(target):
        raise ValueError("Need positive and fallback training examples")
    if stable is None:
        return torch.where(positive, .35/count, .65/(len(target)-count))
    if stable.shape != target.shape or (stable & positive).any():
        raise ValueError("Bad stable anchor labels")
    other = ~(positive | stable)
    if not stable.any() or not other.any():
        raise ValueError("Need stable and non-rescuable fallback histories")
    return (.35*positive.float()/count + .35*stable.float()/stable.sum()
            + .30*other.float()/other.sum())


def _fit(model, history, target, allowed, check, steps=256, stable=None):
    """Fit only on verified training scenes, including stable F anchors."""
    opt = torch.optim.Adam(model.parameters(), lr=.001)
    positive = target > 0
    weight = _weights(target, stable)
    losses = []
    model.train()
    for k in range(steps):
        if k % 16 == 0:
            check()
        logits, _ = model(history)
        loss = (F.cross_entropy(_mask(logits, allowed), target, reduction="none") * weight).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        losses.append(loss.detach())
    with torch.no_grad():
        logits, values = model.eval()(history)
        if not (torch.isfinite(logits).all() and torch.isfinite(values).all()):
            raise RuntimeError("Nonfinite fitted model")
        pred = choose(logits, allowed)
    return opt, dict(updates=steps, first=float(losses[0]), last=float(losses[-1]), threshold=THRESHOLD,
                     stable_interventions=int((stable & (pred != 0)).sum()) if stable is not None else None,
                     correct_positive=int((positive & (pred == target)).sum()),
                     false_interventions=int((~positive & (pred != 0)).sum()))


def _holdout(dest, info, check):
    """Fresh groups only. Never split snapshots of the same scene across stages."""
    from . import panel
    remaining = HOLDOUT.copy()
    selected = []
    used = set(info["pools"])
    for b in range(8):
        check()
        folder, seed = dest/f"independent{b:02d}", 3390000+b*100
        if seed in used:
            raise ValueError("Hold-out overlaps training")
        used.add(seed)
        panel.collect(folder, seed, check)
        picks, sources = [], set()
        pool = list(enumerate(read(folder/"states.json")))
        random.Random(seed).shuffle(pool)
        for i, r in pool:
            key = r["stage"]
            if remaining.get(key, 0) and r["source"] not in sources:
                picks.append(dict(index=i, seed=seed, source=r["source"], stage=key, age=r["age"]))
                sources.add(r["source"])
                remaining[key] -= 1
        for start in range(0, len(picks), 64):
            selected.append((folder, picks[start:start+64]))
        if not any(remaining.values()):
            break
    write(dest/"holdout.json", dict(selected=[r for _, part in selected for r in part],
                                    remaining=remaining))
    if any(remaining.values()):
        return []
    return selected


def _judge(items, branch):
    """Count paired full-episode outcomes, not short-window proxies."""
    wins, lost, stable_lost, new_events, cases, unconfirmed = [], [], [], [], [], []
    for item in items:
        base, alt = item["F"], item[branch]
        key = [item["seed"], item["source"]]
        if base["clean_carry"] and not alt["clean_carry"]:
            lost.append(key)
            if item["stage"] == "stable":
                stable_lost.append(key)
        if alt["clean_carry"] and not base["clean_carry"]:
            (wins if alt["changed"] else unconfirmed).append(key)
        added = [k for k in EVENTS if alt[k] and not base[k]]
        if added:
            new_events.append(dict(scene=key, added=added))
        if not base["clean_carry"] and not alt["clean_carry"]:
            good = [j+1 for j, r in enumerate(item["single"]) if r["clean_carry"] and r["changed"]
                    and item["allowed"][j+1]]
            t, action = item["first"][branch]
            reason = ("no_single_rescue" if not good else "no_intervention" if t < 0
                      else "later_than_probe" if t > 0 else "different_action" if action not in good
                      else "subsequent_decisions_or_repeat_variation")
            cases.append(dict(scene=key, reason=reason, single_clean=good))
    net = len(wins)-len(lost)
    return dict(gained=wins, lost=lost, stable_lost=stable_lost, net=net,
                new_events=new_events, unresolved=cases, no_command_gain=unconfirmed,
                eligible=net >= 4 and not stable_lost and not new_events)


def _independent(dest, model, info, groups, check):
    from . import panel
    allowed = info["allowed"]
    fixed = next((j for j in (5, 4, 2, 3, 1) if allowed[j]), 0)
    items = []
    for b, (folder, picks) in enumerate(groups):
        check()
        n = len(picks)
        indices = [p["index"] for p in picks for _ in range(8)]
        first = torch.full((n, 8, 2), -1, dtype=torch.long, device="cuda:0")
        forced = first.new_tensor([j if allowed[j] else 0 for j in range(1, 6)])
        mask = torch.tensor(allowed, device=first.device)

        @torch.no_grad()
        def select(c, obs, t):
            choices = torch.zeros_like(first[:, :, 0])
            choices[:, 1] = fixed
            logits, value = model(c.history[2::8])
            if not (torch.isfinite(logits).all() and torch.isfinite(value).all()):
                raise RuntimeError("Nonfinite hold-out inference")
            choices[:, 2] = choose(logits, mask)
            if t == 0:
                choices[:, 3:] = forced
            choices = torch.where(c.ready_mask.view(n, 8), choices, 0)
            intervene = (first[:, :, 0] < 0) & (choices != 0)
            first[:, :, 0].masked_fill_(intervene, t)
            first[:, :, 1].copy_(torch.where(intervene, choices, first[:, :, 1]))
            return choices.flatten()

        scores = panel.evaluate(folder, indices, select, dest/f"hold{b:02d}", check)
        if len(scores) != n*8:
            raise ValueError("Missing hold-out outcomes")
        for i, (meta, initial) in enumerate(zip(picks, first.tolist())):
            block = scores[8*i:8*i+8]
            pairs = {}
            for j, name in [(1, "fixed"), (2, "S")]:
                t, action = initial[j]
                pairs[name] = [-1, -1] if t + meta["age"] >= round(block[j]["seconds"]*50) else [t, action]
            items.append(dict(**meta, F=block[0], fixed=block[1], S=block[2],
                              single=block[3:], first=pairs, allowed=allowed))
    if (Counter(r["stage"] for r in items) != Counter(HOLDOUT)
            or len({(r["seed"], r["source"]) for r in items}) != sum(HOLDOUT.values())):
        raise RuntimeError("Hold-out must contain 96 distinct sources")
    write(dest/"holdout-scores.json", items)
    by_stage = {stage: _judge([r for r in items if r["stage"] == stage], "S")
                for stage in HOLDOUT}
    for group in by_stage.values():
        group.pop("eligible")  # gate applies across all 96, not per stratum
    return dict(fixed_action=fixed, F=sum(r["F"]["clean_carry"] for r in items), S_by_stage=by_stage,
                fixed=_judge(items, "fixed"), S=_judge(items, "S"))


def _budget(check, seconds):
    start = monotonic()
    def remaining():
        check()
        if monotonic()-start >= seconds:
            raise TimeoutError("Teacher stage time cap")
    return remaining


def _supervised(root, check):
    from .policy import Model
    dest = root/"P2"
    dest.mkdir()
    started = monotonic()
    history, target, stable, info = dataset(root)
    write(dest/"training.json", info)
    if info["n_positive"] < 12:
        return dict(status="insufficient_labels", eligible=False, updates=0, models={},
                    supervised_updates=0, ppo_gradient_updates=0)
    torch.manual_seed(SEED)
    model = Model().to("cuda:0")
    allowed = torch.tensor(info["allowed"], device="cuda:0")
    opt, fit = _fit(model, history.cuda(), target.cuda(), allowed, check, stable=stable.cuda())
    path = dest/"S.pt"
    save(path, dict(version=VERSION, model=model.state_dict(), allowed=info["allowed"],
                    threshold=THRESHOLD, optimizer=opt.state_dict(), seed=SEED, fit=fit,
                    cpu_rng=torch.get_rng_state(), gpu_rng=torch.cuda.get_rng_state()))
    fit["seconds"] = monotonic()-started
    write(dest/"fit.json", fit)
    groups = _holdout(dest, info, check)
    result = dict(eligible=False, models={"S": str(path)}, fit=fit, updates=0,
                  supervised_updates=fit["updates"], ppo_gradient_updates=0)
    if not groups:
        return dict(result, status="insufficient_holdout")
    summary = _independent(dest, model, info, groups, check)
    write(dest/"comparison.json", summary)
    return dict(result, status="checked" if summary["S"]["eligible"] else "holdout_failed",
                passed=summary["S"]["eligible"],
                elapsed=monotonic()-started, summary=summary)


def run(root, check, screen):
    """Enter PPO only after the prespecified independent check and floor test."""
    root = Path(root)
    p2_check = _budget(check, 3590)
    result = _supervised(root, p2_check)
    result["version"] = VERSION
    write(root/"P2"/"result.json", result)
    if not result.get("passed"):
        return result
    gc.collect()
    torch.cuda.empty_cache()
    p2_check()
    if screen(Path(result["models"]["S"])):
        result.update(status="rule_passed", eligible=True)
    else:
        p2_check()
        result.update(_train_groups(root, check))
    write(root/"learn.json", result)
    return result


GAMMA, LAM, CLIP = .995, .97, .2
STAGES = ("floor", "loaded", "late", "stable")


def returns(reward, decision, done, timeout, terminal_value, value, bootstrap,
            gamma=GAMMA, lam=LAM):
    """Semi-Markov lambda returns. Discount every 20 ms, mix only at a decision.

    While the option is active there is no new action probability. A segment
    ending mid-option bootstraps once. A timeout uses the final observation,
    never the initial value of the next episode.
    """
    result = torch.empty_like(value)
    tail = bootstrap
    for t in reversed(range(len(reward))):
        if t+1 < len(reward):
            tail = torch.where(decision[t+1], (1-lam)*value[t+1] + lam*tail, tail)
        tail = torch.where(done[t], torch.where(timeout[t], terminal_value[t], 0.), tail)
        tail = reward[t] + gamma*tail
        result[t] = tail
    return result


def _update(model, opt, data, boot, stable, allowed):
    x, action, old, mask, value, reward, done, timeout, final = data
    target = returns(reward, mask, done, timeout, final, value, boot).flatten()
    adv = target-value.flatten()
    x = x.flatten(0, 1)
    action, old, mask = action.flatten(), old.flatten(), mask.flatten()
    active = mask.nonzero().flatten()
    if not torch.isfinite(target).all():
        raise RuntimeError("Nonfinite return")
    if len(active):
        advantage = adv[active]
        adv = (adv-advantage.mean()) / advantage.std(unbiased=False).clamp_min(1e-5)
        with torch.no_grad():
            logits = _mask(model(x[active])[0], allowed)
            replay = logits.log_softmax(1).gather(1, action[active, None]).flatten()
            if not (replay-old[active]).abs().max() <= 1e-4:
                raise RuntimeError("On-policy sample mismatch")
    # One full-batch clipped update per epoch. No actor or imitation step on
    # an empty decision batch. Critics see the actual intervening frames.
    for _ in range(3):
        logits, pred = model(x)
        loss = .5*(pred-target).square().mean()
        if len(active):
            lp = _mask(logits[active], allowed).log_softmax(1)
            ratio = (lp.gather(1, action[active, None]).flatten()-old[active]).exp()
            a = adv[active]
            loss -= torch.minimum(ratio*a, ratio.clamp(1-CLIP, 1+CLIP)*a).mean()
            loss += .001*(lp.exp()*lp).sum(1).mean()
            if len(stable):
                anchor = _mask(model(stable)[0], allowed).log_softmax(1)
                loss -= .15 * anchor[:, 0].mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
    return dict(actor_steps=3 if len(active) else 0, value_steps=3, decisions=len(active),
                loss=float(loss.detach()))


def _mix(progress):
    if progress >= .75:
        return (1., 0., 0., 0.)
    if progress >= .4:
        return (.60, .15, .15, .10)
    return (.30, .25, .25, .20)


class Pool:
    """Verified training snapshots only. Replace entries with fresh floor states."""
    def __init__(self, root, device, seed):
        from harbor.pointgoal_v3.bank import Snapshot
        self.rng = random.Random(seed+3)
        self.refreshes = Counter()
        self.pools = {name: [] for name in STAGES[1:]}
        records, histories, self.sources = [], [], []
        for folder in batches(root):
            origin = read(folder/"spec.json")["seed"]
            states = read(folder/"states.json")
            history = load(folder/"history.pt")
            record = Snapshot(load(folder/"bank.pt"))
            if len(states) != len(history) or len(states) != len(record):
                raise ValueError("Misaligned time histories")
            for row in states:
                self.pools[row["stage"]].append(len(self.sources))
                self.sources.append(origin*1024 + row["source"])
            histories.append(history)
            records.append(record)
        bank = Snapshot.cat(records)
        self.bank = Snapshot({k: v.to(device) for k, v in bank.data.items()})
        self.history = torch.cat(histories).to(device)
        self.order = {name: deque() for name in self.pools}
        if not all(self.pools.values()):
            raise ValueError("Need all three snapshot stages for matched training")

    def draw(self, number, progress, used):
        # One source can appear at most twice in a rollout, across all pools.
        groups = self.rng.choices(range(4), weights=_mix(progress), k=number)
        picks = []
        for i, group in enumerate(groups):
            if not group:
                continue
            name = STAGES[group]
            q = self.order[name]
            for _ in range(len(self.pools[name])):
                if not q:
                    q.extend(self.rng.sample(self.pools[name], len(self.pools[name])))
                key = q.popleft()
                source = self.sources[key]
                if used[source] < 2:
                    picks.append((i, group, key, source))
                    used[source] += 1
                    break
        return picks

    def replace(self, stage, record, history, ids, source):
        if not len(ids):
            return
        pool = self.pools[stage]
        ids = ids[:len(pool)]
        start = self.refreshes[stage]
        dst = ids.new_tensor([pool[(start+i) % len(pool)] for i in range(len(ids))])
        for k, tensor in self.bank.data.items():
            tensor.index_copy_(0, dst, record.data[k].index_select(0, ids))
        self.history.index_copy_(0, dst, history.index_select(0, ids))
        for k, scene in zip(dst.tolist(), source[ids].tolist()):
            self.sources[k] = scene
        self.refreshes[stage] += len(ids)


class Episode:
    """Track complete floor results separately from suffix-only training samples."""
    def __init__(self, env):
        self.env = env
        self.dual_seen = torch.zeros_like(env.ids, dtype=torch.bool)
        self.previous_air = self.dual_seen.clone()
        self.regrasp = self.dual_seen.clone()
        self.landed = self.dual_seen.clone()
        self.supported = self.dual_seen.clone()
        self.origin = env.goal[:, :2].new_zeros((env.num_envs, 2))
        self.off = torch.zeros_like(env.ids)

    def step(self, metrics):
        env, p = self.env, self.env.p
        impulses = p.armor.tensor
        arms = impulses[:, :2]+impulses[:, 2:4]
        dual = (arms[:, :, 0] > 2e-5).all(1)
        air = metrics["height_m"] > .05
        support = dual & air & (arms[:, :, 1] > 0).all(1)
        xy = p.pos[:, p.box, :2]
        self.regrasp |= self.dual_seen & (self.off >= 5) & dual
        self.dual_seen |= dual
        self.off = torch.where(dual, 0, self.off+1)
        self.landed |= self.previous_air & (impulses[:, 8, 0] > 0)
        self.previous_air |= air
        self.origin = torch.where((support & ~self.supported)[:, None], xy, self.origin)
        self.supported |= support
        vector = env.goal[:, :2] - env.box_start[:, :2]
        progress = ((xy-self.origin)*vector).sum(1)
        from tacdex.objects import support_height
        air_goal = (env.goal[:, 2]-support_height("box", env.size, env.goal_rot) > .05)
        return (metrics["success"] & self.supported & air_goal & (vector.norm(dim=1) > .12)
                & (progress >= .5*vector.square().sum(1)) & ~self.regrasp & ~self.landed
                & ~env.dropped & ~env.tipped & ~env.chassis_touched & ~env.endpoint_touched)

    def clear(self, ids):
        for x in (self.dual_seen, self.previous_air, self.regrasp, self.landed,
                  self.supported, self.off, self.origin):
            x[ids] = 0


class Session:
    """One on-policy experiment. The world continues across 24-frame cuts."""
    def __init__(self, root, arm, seed, supervised):
        from .policy import Model, Control32
        from harbor.teacher22.edge_control import teacher, freeze
        from harbor.pointgoal_v3.bank import Bank
        from harbor.teacher22.edge_ppo import digest
        # Manual resets preserve the actual terminal observation for bootstraps.
        self.env, frozen = teacher(N, seed, False)
        env = self.env
        freeze(frozen, 303)
        self.anchor = digest(frozen.state_dict().values())
        self.c = Control32(env, frozen)
        self.bank = Bank(env, self.c)
        dev = env.p.q.device
        torch.manual_seed(seed)
        self.model = Model().to(dev)
        if arm == "C":
            self.model.load_state_dict(load(supervised)["model"])
        self.initial = digest(self.model.state_dict().values())
        self.opt = torch.optim.Adam(self.model.parameters(), lr=.0002)
        x, _, stable, info = dataset(root)
        self.allowed = torch.tensor(info["allowed"], device=dev)
        self.stable = x[stable].to(dev)
        self.pool = Pool(root, dev, seed) if arm in ("B", "C") else None
        self.roll_rng = torch.Generator(device=dev).manual_seed(seed+10)
        self.episode = Episode(env)
        self.group = torch.zeros_like(env.ids)
        self.source = -(env.ids+1)
        self.serial = N
        self.clock = 0
        self.seen = torch.zeros_like(env.ids, dtype=torch.bool)
        self.intervened = torch.zeros_like(env.ids, dtype=torch.bool)
        self.obs = env.get_observations()
        self.ring = {}
        self.used = Counter()
        if self.pool:
            self.first = self.bank.save(env.ids)
            self.hist0 = torch.zeros_like(self.c.history)
            self.install(env.ids, 0.)
        self._observe()

    @torch.inference_mode()
    def install(self, ids, progress):
        picks = self.pool.draw(len(ids), progress, self.used)
        if picks:
            pos, group, rows, scene = ids.new_tensor(picks).T
            dst = ids[pos]
            self.obs = self.bank.restore(self.pool.bank, dst, rows)
            self.c.history[dst] = self.pool.history[rows]
            self.group[dst], self.source[dst] = group, scene
            age = self.pool.bank.data["env.episode_length_buf"][rows]
            if not torch.equal(self.env.episode_length_buf[dst], age):
                raise RuntimeError("Rejected misaligned snapshot")
            self.installed = dst

    @torch.inference_mode()
    def _observe(self):
        self.prior = self.c.history
        self.c.features(self.obs)
        if getattr(self, "installed", None) is not None:
            idx = self.installed
            if (not self.c.ready_mask[idx].all() or self.c.used[idx].any()
                    or (self.c.state[idx].abs() > 1e-6).any()):
                raise RuntimeError("Restored history not eligible for a decision")
            self.installed = None

    @torch.inference_mode()
    def _capture(self):
        # Store only ready boundaries. At these points no previous duration
        # remains, so restored histories do not need a stale option timer.
        ready = self.c.ready_mask & ~self.c.used & (self.group == 0)
        ids = self.env.ids[ready & ~self.seen]
        if len(ids):
            snap = self.bank.save(ids)
            for k, dst in self.first.data.items():
                dst.index_copy_(0, ids, snap.data[k])
            self.hist0[ids] = self.prior[ids]
        self.seen |= ready
        if self.clock % 5 == 0:
            self.ring[self.clock] = (self.bank.save(self.env.ids), self.prior, ready, self.source.clone())
            self.ring.pop(self.clock-85, None)

    @torch.inference_mode()
    def _refresh(self, done, clean):
        # Label fresh floor states only when their outcome becomes observable.
        for key, select in (("stable", clean), ("loaded", ~clean)):
            ids = self.env.ids[done & self.seen & select & ~self.intervened]
            self.pool.replace(key, self.first, self.hist0, ids, self.source)
        # At clock t the fifth consecutive absent frame implies onset t-4.
        at = ((self.clock-79)//5)*5
        if at in self.ring:
            record, hist, ready, src = self.ring[at]
            ids = self.env.ids[ready & (src == self.source) & ~self.intervened & (self.episode.off == 5)]
            self.pool.replace("late", record, hist, ids, src)

    @torch.inference_mode()
    def _reset(self, done, progress):
        env, c = self.env, self.c
        ids = env.ids[done]
        # Rebuilding observations advances Cartesian feedback. Undo this only
        # for the peers that already had their next observation computed.
        peers = env.ids[~done]
        live = self.bank.save(peers)
        env.reset(ids)
        self.obs = self.bank.restore(live, peers)
        c.edge[ids] = 0
        c.face[ids] = 0
        c.used[ids] = False
        self.group[ids] = 0
        self.source[ids] = -(self.serial+1+env.ids[:len(ids)])
        self.serial += len(ids)
        self.episode.clear(ids)
        self.seen[ids] = False
        self.intervened[ids] = False
        if self.pool:
            self.install(ids, progress)

    @torch.no_grad()
    def collect(self, progress, check):
        env, c = self.env, self.c
        if self.clock:
            self.used = Counter(self.source[self.group != 0].tolist())
        storage, counts, sources = [], [], []
        for _ in range(H):
            check()
            if self.pool and progress < .75:
                self._capture()
            # No stochastic draw for a held action. A continuing option is not
            # a new sample, even when it crosses an optimizer boundary.
            x = c.history
            ready = c.ready_mask
            logits, value = self.model(x)
            action = torch.zeros_like(env.ids)
            old = torch.zeros_like(value)
            idx = env.ids[ready]
            if len(idx):
                lp = _mask(logits[idx], self.allowed).log_softmax(1)
                sampled = torch.multinomial(lp.exp(), 1, generator=self.roll_rng)
                action[idx] = sampled.flatten()
                old[idx] = lp.gather(1, sampled).flatten()
            cmd = c.act(self.obs, action)
            self.obs, reward, done, extra = env.step(cmd)
            m = extra["metrics"]
            guard, _ = c.after(m["applied_action"], done)
            clean = self.episode.step(m)
            invalid = (env.p.history_t.bool() | ~(guard <= 1e-6) | ~torch.isfinite(env.p.q).all(1)
                       | ~torch.isfinite(cmd).all(1) | ~torch.isfinite(c.audit).all(1)
                       | ~torch.isfinite(x).all((1, 2)) | ~torch.isfinite(logits).all(1)
                       | ~torch.isfinite(value) | ~torch.isfinite(reward))
            if invalid.any():
                raise RuntimeError(f"Control or simulation failure at {self.clock}: {env.ids[invalid].tolist()}")
            wheel = (c.audit[:, 10:12]-c.audit[:, 12:14]).abs().amax(1) > 1e-6
            yaw = (c.audit[:, 7]-c.audit[:, 9]).abs() > 1e-6
            arm = c.audit[:, 14].abs() > 1e-6
            changed = arm | (yaw & wheel)
            eligible = c.loaded & c.air
            floor = self.group == 0
            sources.append(torch.stack((self.source, torch.where(ready, self.source, 0))))
            counts.append(torch.stack([*(self.group == i for i in range(4)), eligible, ready,
                action != 0, c.drive_gate, wheel & c.drive_gate, c.arm_gate, arm, changed, done, done & floor,
                m["success"] & floor, clean & floor, done & env.dropped, done & env.tipped,
                done & env.chassis_touched, done & env.endpoint_touched, extra["time_outs"]]).sum(1))
            if self.pool and progress < .75:
                self.intervened |= action != 0
                self._refresh(done, clean)
            timeout = extra["time_outs"]
            terminal_value = torch.zeros_like(value)
            if done.any():
                if timeout.any():
                    # Control.after has already cleared terminal histories.
                    # Reconstruct the real last observation before reset.
                    cleared = c.history
                    c.history = x
                    c.features(self.obs)
                    terminal_value = self.model(c.history)[1]
                    c.history = cleared
                self._reset(done, progress)
            storage.append((x, action, old, ready, value, reward, done, timeout, terminal_value))
            self.clock += 1
            self._observe()
        batch = tuple(torch.stack(col) for col in zip(*storage))
        bootstrap = self.model(c.history)[1]
        names = (*STAGES, "candidate_frames", "decisions", "interventions", "drive_frames",
                 "wheel_change_frames", "arm_frames", "arm_change_frames", "changed_frames",
                 "ends", "floor_ends", "floor_hits", "floor_clean",
                 "drops", "tipped", "chassis", "wrist", "timeouts")
        totals = dict(zip(names, torch.stack(counts).sum(0).tolist(), strict=True))
        origins = torch.stack(sources)
        return batch, bootstrap, totals, [set(col.unique().tolist())-{0} for col in origins.unbind(1)]

    def checkpoint(self, path, info):
        from harbor.teacher22.edge_ppo import digest
        if digest(self.c.actor.state_dict().values()) != self.anchor:
            raise RuntimeError("Frozen F changed")
        if not all(torch.isfinite(t).all() for t in self.model.parameters()):
            raise RuntimeError("Nonfinite model")
        save(path, dict(version=VERSION, seed=info["seed"], model=self.model.state_dict(),
                        optimizer=self.opt.state_dict(),
                        threshold=THRESHOLD, allowed=self.allowed.tolist(), info=info,
                        env_rng=self.env.rng.get_state(), cpu_rng=torch.get_rng_state(),
                        gpu_rng=torch.cuda.get_rng_state(), action_rng=self.roll_rng.get_state(),
                        sampler_rng=self.pool.rng.getstate() if self.pool else None,
                        sources=self.source, groups=self.group, age=self.env.episode_length_buf,
                        serial=self.serial, resume_world=False, fresh_rollout_required=True))


def _train(root, check, arm, seed, seconds, dest, supervised, charge=0.):
    dest.mkdir(parents=True)
    start = monotonic()-charge
    deadline = start+seconds
    session = Session(root, arm, seed, supervised)
    totals, interval = Counter(), Counter()
    seen, active, recent, recent_ready = set(), set(), set(), set()
    last, step, milestone, longest = start, 0, 1, 10.

    def info():
        elapsed = monotonic()-start
        return dict(arm=arm, seed=seed, rounds=step, env_steps=step*N*H,
                    duration_s=elapsed, budget_s=seconds, charged_fit_s=charge,
                    initial_sha=session.initial, frozen_sha=session.anchor,
                    sources=len(seen), decision_sources=len(active), totals=dict(totals),
                    decisions_s=totals["decisions"]/elapsed,
                    arm_change_rate=totals["arm_change_frames"]/max(1, totals["arm_frames"]),
                    wheel_change_rate=totals["wheel_change_frames"]/max(1, totals["drive_frames"]),
                    refreshed=dict(session.pool.refreshes) if session.pool else {})

    with (dest/"progress.jsonl").open("x", encoding="utf-8") as log:
        while monotonic()+longest+5 < deadline:
            check()
            before = monotonic()
            data, bootstrap, metrics, origins = session.collect((before-start)/seconds, check)
            optim = _update(session.model, session.opt, data, bootstrap, session.stable, session.allowed)
            if optim["decisions"] != metrics["decisions"]:
                raise RuntimeError("Policy mask mismatch")
            metrics.update(actor_steps=optim["actor_steps"], value_steps=optim["value_steps"])
            totals.update(metrics)
            interval.update(metrics)
            seen.update(origins[0])
            recent.update(origins[0])
            active.update(origins[1])
            recent_ready.update(origins[1])
            step += 1
            now = monotonic()
            longest = max(longest, (now-before)*1.5)
            if now-last >= 60 or now+longest+5 >= deadline:
                row = dict(info(), interval_s=now-last, interval=dict(interval), loss=optim["loss"],
                           interval_sources=len(recent), interval_decision_sources=len(recent_ready),
                           decisions_interval_s=interval["decisions"]/(now-last),
                           interval_wheel_fraction=interval["wheel_change_frames"]/max(1, interval["drive_frames"]))
                print(json.dumps(row, allow_nan=False), file=log, flush=True)
                print("P3", arm, step, round(now-start), totals["decisions"], totals["floor_clean"], flush=True)
                last = now
                interval.clear()
                recent.clear()
                recent_ready.clear()
            if milestone <= 3 and now-start >= seconds*milestone/4:
                session.checkpoint(dest/f"q{milestone}.pt", info())
                milestone += 1
    if not totals["actor_steps"] or not totals["interventions"] or not totals["changed_frames"]:
        raise RuntimeError("No actual training decisions")
    path = dest/"last.pt"
    session.checkpoint(path, info())
    out = dict(info(), path=str(path))
    write(dest/"result.json", out)
    return out


def _train_groups(root, check):
    check = _budget(check, 3*3600)
    cost = read(root/"P2"/"fit.json")["seconds"]
    sup = root/"P2"/"S.pt"
    results, models = {}, {"S": str(sup)}
    for arm in "ABC":
        check()
        gc.collect()
        torch.cuda.empty_cache()
        outcome = _train(root, check, arm, SEED, 3550, root/"P3"/arm, sup, cost if arm == "C" else 0.)
        results[arm] = outcome
        models[arm] = outcome["path"]
    if results["A"]["initial_sha"] != results["B"]["initial_sha"]:
        raise RuntimeError("Unmatched PPO initialization")
    common = sum(read(d/f)["seconds"] for d in batches(root) for f in ("collected.json", "search.json"))
    for r in results.values():
        r["including_common_s"] = common+r["duration_s"]
    return dict(status="trained", eligible=True, models=models, training=results,
                updates=sum(r["rounds"] for r in results.values()),
                ppo_gradient_updates=sum(r["totals"]["value_steps"] for r in results.values()),
                decision_rate_ratio=results["B"]["decisions_s"]/results["A"]["decisions_s"])


def retrain(root, check, arm, seed, seconds):
    """Fresh model seed and simulation. Development / verification handled by review."""
    from .policy import Model
    root = Path(root)
    if arm not in ("A", "B", "C", "S") or seed == SEED:
        raise ValueError("Select a valid arm and an independent seed")
    dest = root/"replication"/f"{arm}-{seed}"
    start = monotonic()
    sup = root/"P2"/"S.pt"
    if arm in ("S", "C"):
        dest.mkdir(parents=True)
        x, y, stable, info = dataset(root)
        torch.manual_seed(seed)
        model = Model().cuda()
        opt, fit = _fit(model, x.cuda(), y.cuda(), torch.tensor(info["allowed"], device="cuda:0"),
                        check, stable=stable.cuda())
        sup = dest/"S.pt"
        save(sup, dict(version=VERSION, model=model.state_dict(), optimizer=opt.state_dict(),
                       allowed=info["allowed"], threshold=THRESHOLD, fit=fit, seed=seed,
                       cpu_rng=torch.get_rng_state(), gpu_rng=torch.cuda.get_rng_state()))
        if arm == "S":
            return sup
    result = _train(root, check, arm, seed, min(seconds, 3550), dest/"ppo", sup, monotonic()-start)
    return Path(result["path"])
