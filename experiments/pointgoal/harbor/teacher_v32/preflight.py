"""3.2.1. Disposable backward smoke on training snapshots."""
import sys
import time
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch

from harbor.pointgoal.core import read, write_json
from harbor.pointgoal_v3 import probe
from harbor.teacher_review_v31.experiment import fetch, Bank, Snapshot, Control31, teacher, freeze, STATIC

from .policy import Control32, Model

ROOT = Path(__file__).resolve().parents[1]/"runs/pointgoal-v31-local01"


@torch.no_grad()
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
    src = sources[ix]
    net = Model().to(device)
    opt = torch.optim.Adam(net.parameters(),lr=.0003)
    def sample(kind, size, count=128, generator=None):
        return noise[env.episode_length_buf.clamp_max(1000),src]
    torch.cuda.reset_peak_memory_stats()
    for r in range(3):
        c = Control32(env,actor)
        obs = Bank(env,c).restore(bank,env.ids,ix)
        storage = []
        torch.cuda.synchronize()
        begin = time.perf_counter()
        with patch("tacdex.env.sample_surface",sample):
            for t in range(6144//n):
                with torch.inference_mode():
                    c.features(obs)
                    logits, value = net(c.history)
                    move = torch.distributions.Categorical(logits=logits).sample()
                    if r == 0:
                        move.zero_()
                    action = c.act(obs,move)
                    if r == 0:
                        assert (action-c.base).abs().max()<=1e-6
                    saved = (c.history,c.ready_mask,move)
                    obs,reward,done,extra = env.step(action)
                    error,delta = c.after(extra["metrics"]["applied_action"],done)
                    storage.append((*saved,reward.reshape(-1),error))
        x,mask,move,y,guard = [torch.cat(seq) for seq in zip(*storage)]
        assert guard.max()<=1e-6 and mask.any() and x.isfinite().all()
        with torch.enable_grad():
            logits,value = net(x[mask])
            loss = torch.nn.functional.cross_entropy(logits,move[mask]) + (value-y[mask]).square().mean()
            opt.zero_grad()
            loss.backward()
            assert torch.isfinite(torch.nn.utils.clip_grad_norm_(net.parameters(),1.))
            opt.step()
        torch.cuda.synchronize()
        seconds = time.perf_counter()-begin
        row = dict(n=n, seconds=seconds,decisions=int(mask.sum()), decisions_s=float(mask.sum())/seconds,
                   distinct=int(src[mask.reshape(-1,n).any(0)].unique().numel()),
                   peak_mb=torch.cuda.max_memory_allocated()/1048576,guard=float(guard.max()),
                   smoke_updates=1,teacher_updates=0)
        results.append(row)
        print(row,flush=True)
    return results


if __name__=="__main__":
    write_json(Path(sys.argv[2]),bench(int(sys.argv[1])))
