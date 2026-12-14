"""v3.0. Train-only F state library. No development trajectories or scores."""
from collections import deque
from pathlib import Path
import sys

import torch

from harbor.pointgoal.core import read, save, sha, tick, write_json
from harbor.pointgoal.environment import _sample_cases
from harbor.teacher22.edge_control import Control, freeze, teacher
from .bank import Bank, Snapshot
from .probe import early_gate
from .panel import PARENT


def build(root, seed=336303, n=256):
    p1 = read(root/"p1/finished.json")
    assert p1["restore_ok"]
    pre_only = not p1["phases"]["loaded"]["passed"]
    dest = root/"library"
    dest.mkdir()
    started = tick()
    env, actor = teacher(n, seed, False)
    freeze(actor, PARENT)
    c = Control(env, actor, "F")
    bank = Bank(env, c)
    pools = [[], [], []]
    sources = [[], [], []]
    with torch.inference_mode():
        env.rng.manual_seed(seed+1)
        rng = torch.Generator(device=env.device).manual_seed(seed)
        cases = _sample_cases(torch.ones_like(env.ids), "box", rng, "train")
        env.reset(env.ids, cases)
        obs = env.get_observations()
        active = torch.ones_like(env.ids, dtype=torch.bool)
        touched = ~active
        first = torch.full_like(env.ids, -1)
        pre = ~active
        lost = torch.zeros_like(env.ids)
        ring = deque(maxlen=4)
        prior_loss = ~active
        for t in range(1000):
            if not pre_only and t % 10 == 0:
                ring.append((t, bank.save(env.ids)))
            early = early_gate(obs)[:, 0] & (obs["context"][:, 1] >= .5)
            load = obs["supported"][:, 0].bool()
            before = early & ~pre & ~touched
            hit = load & (first < 0)
            prior = (lost >= 5) & (first >= 0) & ~prior_loss
            # A full five-frame loss is known at t. Select the boundary
            # 25-34 frames before it, retaining only loaded snapshots.
            for j, valid in enumerate((before, hit, prior)):
                if pre_only and j != 0:
                    continue
                idx = (valid & active & (t < 960)).nonzero().flatten()
                if not len(idx):
                    continue
                if j == 2:
                    at, snap = ring[0]
                    idx = idx[(first[idx] <= at) & snap.data["obs.supported"][idx, 0].bool()]
                    if not len(idx):
                        continue
                    part = snap.select(idx)
                else:
                    part = bank.save(idx)
                pools[j].append(part)
                sources[j].append(idx)
            pre |= before
            prior_loss |= prior
            first[hit] = t
            c.features(obs)
            action = c.act(obs, torch.zeros_like(c.state))
            obs, _, done, extra = env.step(action)
            err, _ = c.after(extra["metrics"]["applied_action"], done)
            if (active & ((env.p.history_t != 0) | ~torch.isfinite(env.p.q).all(1)
                          | ~(err <= 1e-6))).any():
                raise RuntimeError("Invalid library trajectory")
            a = env.p.armor.tensor
            arms = a[:, :2, 0] + a[:, 2:4, 0] > 2e-5
            touched |= arms.any(1)
            lost = torch.where(arms.all(1) | (first < 0), 0, lost + 1)
            active &= ~done
            if (t+1) % 100 == 0:
                print(t+1, [sum(map(len, p)) for p in pools], round(tick()-started, 2), flush=True)
            if pre_only and (pre | touched | ~active).all():
                break
    report = dict(n=n, seed=seed, steps=n*(t+1), parent=PARENT, pools=[])
    for name, pieces, ids in zip(("pre", "load", "risk"), pools, sources):
        if pre_only and name != "pre":
            continue
        if not pieces:
            raise RuntimeError(f"Empty state group {name}")
        snap, indices = Snapshot.cat(pieces), torch.cat(ids)
        assert len(indices.unique()) == len(snap) >= 32
        assert not (snap.data["env.tipped"] | snap.data["env.reached"]).any()
        path = dest/(name+".pt")
        save(path, dict(data=snap.data, source=indices))
        prior = {k:int(snap.data["env."+k].sum()) for k in
                 ("dropped", "chassis_touched", "endpoint_touched")}
        report["pools"].append(dict(name=name, count=len(snap), sha=sha(path), prior=prior))
    report["seconds"] = tick()-started
    write_json(dest/"finished.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    build(Path(sys.argv[1]))
