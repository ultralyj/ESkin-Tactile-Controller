"""Teacher 3.5.0. Only training scenes may enter this dock-start curriculum."""
import json
import time
from datetime import datetime
from pathlib import Path
import sys

import torch
from harbor.teacher_v33 import panel
from harbor.pointgoal_v3.bank import Bank, Snapshot
from harbor.teacher22.edge_control import Control

ROOT = Path("harbor/runs/teacher-v35-local01")


def save_json(path, data):
    tmp = path.with_suffix(".json.part")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=1), encoding="utf8")
    tmp.replace(path)


def save_pt(path, obj):
    tmp = path.with_suffix(".pt.part")
    torch.save(obj, tmp)
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


@torch.inference_mode()
def collect(env, actor, seed, horizon):
    ids = env.ids
    gen = torch.Generator(device=env.device).manual_seed(seed)
    cases = panel._sample_cases(torch.ones_like(ids), "box", gen, "train")
    panel._start(env, seed, cases)
    c = Control(env, actor, "F")
    bank = Bank(env, c)
    seen = torch.zeros_like(ids, dtype=torch.bool)
    snapshots, order = [], []
    obs = env.get_observations()
    err = seen.clone()
    started = time.monotonic()
    for t in range(horizon):
        if t % 10 == 0:
            pick = ids[(obs["context"][:,0] > 0) & ~seen & ~env.tipped & ~env.reached]
            if len(pick):
                seen[pick] = True
                order.append(pick)
                snapshots.append(bank.save(pick))
            if t % 100 == 0:
                print("stage1", seed, t, int(seen.sum()), round(time.monotonic()-started,1),flush=True)
        obs, _, _, info = env.step(actor(obs))
        err |= env.p.history_t.bool() | ~torch.isfinite(env.p.q).all(1)
    if err.any() or not order:
        raise RuntimeError("physics error or missing docks")
    index = torch.cat(order)
    snap = Snapshot.cat(snapshots)
    d = snap.data
    assert d["obs.context"][:,2].max()==0
    assert len(index.unique())==len(index)
    save_pt(ROOT/f"dock-{seed}.pt", dict(source=index.cpu(), seed=seed, n=len(ids),
             data={k:v.cpu() for k,v in d.items()}))
    stats = dict(seed=seed,n=len(ids),docks=len(index),horizon=horizon,seconds=time.monotonic()-started,
                 height_min=float(d["env.size"][:,2].min()),height_max=float(d["env.size"][:,2].max()),
                 profile=obs["armor_profile"][0].tolist(),max_mb=torch.cuda.max_memory_allocated()/2**20)
    save_json(ROOT/f"dock-{seed}.json",stats)
    print(stats,flush=True)


if __name__=="__main__":
    n,start,count,horizon = map(int,sys.argv[1:])
    if not (ROOT/"start.json").exists():
        ROOT.mkdir(parents=True,exist_ok=True)
        now = datetime.now().astimezone()
        save_json(ROOT/"start.json",dict(version="3.5.0",start=now.isoformat(),end=now.timestamp()+28800,
                  role="teacher",parent="303-F",split="train",holdout="not opened",device="local RTX 4060"))
    env,actor = panel._model(n,start)
    for seed in range(start,start+count):
        if (ROOT/f"dock-{seed}.pt").exists():
            raise FileExistsError(seed)
        collect(env,actor,seed,horizon)
