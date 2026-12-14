"""v3.2.0. Compare frozen F sampling on the local GPU. No gradients or test scenes."""
import sys
import time
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch

from harbor.pointgoal.core import read, write_json
from harbor.pointgoal_v3 import probe
from harbor.teacher_review_v31.experiment import fetch, Bank, Snapshot, Control31, teacher, freeze, STATIC

ROOT = Path(__file__).resolve().parents[1]/"runs/pointgoal-v31-local01"


@torch.inference_mode()
def bench(n):
    seed = 321303
    env, actor = teacher(n, seed, False)
    freeze(actor, 303)
    device = env.p.q.device
    with np.load(ROOT/"Apool/floor-0.npz") as d:
        static = {k:torch.as_tensor(d[k], device=device) for k in STATIC}
    noise = probe.clouds(static["size"], seed+1)
    groups = read(ROOT/"Apool/states.json")
    chosen = read(ROOT/"B2/restore.json")["selected"]
    parts, sources = [], []
    for name, group in chosen.items():
        idx = [groups[name]["source"].index(i) for i in group["source"]]
        assert [groups[name]["age"][i] for i in idx] == group["age"]
        parts.append(fetch(ROOT/"Apool"/(name+".pt"), device).select(torch.tensor(idx, device=device)))
        sources.extend(group["source"])
    bank = Snapshot.cat(parts)
    assert len(bank) == 72
    sources = torch.tensor(sources, device=device)
    results = []
    # Balanced initial and late states plus stable controls. Same 128-slot mix at every width.
    ix = (env.ids % 128) % 56 % 32 + ((env.ids % 128)//56)*32
    ix = torch.where((env.ids % 128) >= 112, 64+env.ids%8, ix)
    # Use each of the 32 initial and 32 late snapshots at least once.
    for mode, frames in [("warmup", 8), ("snapshot", 50), ("snapshot", 50),
                         ("floor", 1000) if n == 128 else ("snapshot", 50)]:
        src = env.ids if mode == "floor" else sources[ix]
        def sample(kind, size, count=128, generator=None):
            return noise[env.episode_length_buf.clamp_max(1000), src]
        torch.cuda.synchronize()
        start = time.perf_counter()
        c = Control31(env, actor)
        if mode == "floor":
            env.rng.manual_seed(seed+2)
            env.reset(env.ids, tuple(static[k] for k in STATIC[:5]))
            env.template.copy_(static["scoring_points"])
            env._set_goal(env.ids, static["target_world"], static["goal"], static["rotation"])
        else:
            Bank(env, c).restore(bank, env.ids, ix)
        alive = torch.ones_like(env.ids, dtype=torch.bool)
        totals = torch.zeros((3,n), device=device, dtype=torch.long)
        bad = ~alive
        with patch("tacdex.env.sample_surface", sample):
            obs = env.get_observations()
            for t in range(frames):
                supported = obs["supported"][:,0].bool()
                totals[0] += alive
                totals[1] += alive & supported
                totals[2] += alive & supported & obs["grasp_adjust"][:,20].bool()
                c.features(obs)
                action = c.act(obs, None)
                obs, _, done, extra = env.step(action)
                err, _ = c.after(extra["metrics"]["applied_action"], done)
                bad |= alive & (~(err <= 1e-6) | env.p.history_t.bool() | ~torch.isfinite(env.p.q).all(1))
                alive &= ~done
        torch.cuda.synchronize()
        seconds = time.perf_counter()-start
        assert not bad.any()
        live, load, carry = totals.sum(1).tolist()
        row = dict(mode=mode, n=n, frames=frames, seconds=seconds, active=live, supported=load,
                   carry_supported=carry, carry_per_s=carry/seconds, fraction=carry/live,
                   distinct_sources=int(src.unique().numel()),
                   distinct_carry_sources=int(src[totals[2]>0].unique().numel()), updates=0)
        print(row, flush=True)
        results.append(row)
    return results


if __name__ == "__main__":
    n = int(sys.argv[1])
    assert n in (128,256,512)
    write_json(Path(sys.argv[2]), bench(n))
