"""v3.1.0 A. Record exact pre-step states with paired fixed sensor draws."""
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from harbor.pointgoal.core import read, write_json, sha
from harbor.pointgoal.environment import _sample_cases
from harbor.pointgoal_v3 import probe
from harbor.pointgoal_v3.bank import Snapshot
from harbor.teacher22.edge_control import teacher, freeze, WEIGHTS


class Collector:
    def __init__(self, env):
        self.env = env
        self.first = {}
        self.late = {}
        self.ring = {}
        self.seen = torch.zeros_like(env.ids, dtype=torch.bool)
        self.absent = torch.zeros_like(env.ids)
        self.lost = self.seen.clone()

    def capture(self, bank, obs, active, touched, saved, picks, t):
        ids = self.env.ids
        loaded = obs["supported"][:, 0].bool() & active
        first = ids[loaded & ~self.seen]
        if len(first):
            group = bank.save(first)
            for j, i in enumerate(first.tolist()):
                self.first[i] = (t, group.select(ids[j:j+1]))
        self.seen |= loaded
        a = self.env.p.armor.tensor
        dual = ((a[:, :2, 0]+a[:, 2:4, 0]) > 2e-5).all(1)
        self.absent = torch.where(active & self.seen & ~dual, self.absent+1, 0)
        loss = (self.absent == 5) & ~self.lost
        self.lost |= loss
        # At the pre-action boundary t, the first absent frame was t-5.
        start = ((t-55)//5)*5
        if start in self.ring:
            group = self.ring[start]
            valid = loss & group.data["obs.supported"][:, 0].bool()
            for i in ids[valid].tolist():
                self.late[i] = (start, group.select(ids[i:i+1]))
        if t % 5 == 0:
            self.ring[t] = bank.save(ids)
            self.ring.pop(t-60, None)


@torch.inference_mode()
def collect(root, seed):
    budget = probe.Budget(1800)
    write_json(root/"spec.json", dict(version="3.1.0", seed=seed, device=torch.cuda.get_device_name(),
               frozen=WEIGHTS["303"], script=sha(Path(__file__)), stage_limits_s=[1800,5400,3600,7200,3600,7200],
               test="sealed", updates=0, start=time.time()))
    env, actor = teacher(128, seed, False)
    freeze(actor, 303)
    rng = torch.Generator(device=env.device).manual_seed(seed)
    cases = _sample_cases(torch.ones_like(env.ids), "box", rng, "train")
    noise = probe.clouds(cases[0], seed+1)
    collector = Collector(env)
    for rep in range(2):
        print("F train-only floor pass", rep, flush=True)
        with patch.object(probe, "capture", collector.capture):
            trace, static = probe.rollout(env, actor, noise, np.arange(128), budget, cases=cases,
                                           seed=seed+2, picks={} if rep == 0 else None)
        tag = f"floor-{rep}"
        probe.score(root, tag, trace, static, np.arange(128))
        if rep == 0:
            collector.ring.clear()
            scores = read(root/"floor-0.json")
            stable = [i for i in collector.first if scores[i]["clean_carry"]]
            late = [i for i in collector.late if scores[i]["dropped"] and collector.late[i][0] <= 900]
            loaded = [i for i in collector.first if i not in stable and collector.first[i][0] <= 900]
            print("available loaded/late/clean", len(loaded), len(late), len(stable), flush=True)
            if len(stable) < 8 or min(len(loaded), len(late)) < 32:
                raise RuntimeError("insufficient states")
            groups = {}
            for name, pool, states in [("loaded", loaded[:32], collector.first),
                                       ("late", late[:32], collector.late),
                                       ("stable", stable[:8], collector.first)]:
                bank = Snapshot.cat([states[i][1] for i in pool])
                torch.save(bank.data, root/(name+".pt"))
                groups[name] = dict(source=pool, age=[states[i][0] for i in pool])
            write_json(root/"states.json", groups)
        del trace
    write_json(root/"collected.json", dict(version="3.1.0", seconds=budget.elapsed(), steps=budget.steps,
               updates=0, starts=128, groups={k:len(v["age"]) for k,v in groups.items()}))


if __name__ == "__main__":
    root = Path(sys.argv[1])
    root.mkdir(exist_ok=False)
    try:
        collect(root, int(sys.argv[2]))
    except Exception as exc:
        write_json(root/"failed.json", dict(error=repr(exc)))
        raise
