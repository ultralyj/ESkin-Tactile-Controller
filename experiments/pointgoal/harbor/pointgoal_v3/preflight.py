"""P0 v3.0.0. Re-score frozen replays and profile the unmodified E learner."""
from collections import defaultdict
import gc
from pathlib import Path
import sys
from unittest.mock import patch

import torch

from harbor.pointgoal.core import memory, read, tick, write_json, save
from harbor.teacher22 import edge_train
from harbor.teacher22.edge_metrics import read_replay
from harbor.teacher22.edge_control import RUNS
from tacdex import env as env_module


def archived():
    folder = RUNS / "teacher22-sliptrain01"
    reference, results = {}, {}
    for path in sorted(folder.glob("*.npz")):
        split, _, rows = read_replay(path, reference)
        ref = read(path.with_suffix(".json"))
        assert split == "dev" and len(rows) == len(ref) == 96
        for a, b in zip(rows, ref, strict=True):
            assert all(a[k] == b[k] for k in ("success", "clean_carry", "case", "dropped",
                                               "wrist", "chassis", "tipped", "first_s"))
        results[path.stem] = [sum(r[k] for r in rows) for k in ("success", "clean_carry")]
    assert len(results) == 12
    return results


def scan(folder, n):
    dest = folder / str(n)
    dest.mkdir()
    start = tick()
    with patch.object(edge_train, "N", n):
        trial = edge_train.Trial(dest, "303-E", smoke=True)
        init = tick()-start
        def one():
            t0 = tick()
            batch, bootstrap, counts = trial.collect()
            t1 = tick()
            out = trial.learner.update(batch, bootstrap)
            trial.index += 1
            return dict(collect_s=t1-t0, update_s=tick()-t1, **counts, **out)

        one()
        rows = [one() for _ in range(3)]
        seconds = sum(r["collect_s"] + r["update_s"] for r in rows)
        times = defaultdict(float)
        def measure(name, fun):
            def timed(*args, **kwargs):
                t = tick()
                result = fun(*args, **kwargs)
                times[name] += tick()-t
                return result
            return timed
        c = trial.c
        env = c.env
        with (patch.object(c, "features", measure("F_features", c.features)),
              patch.object(env.p, "advance", measure("physics_including_contacts", env.p.advance)),
              patch.object(env_module, "encode_pair", measure("cloud", env_module.encode_pair)),
              patch.object(env, "_error", measure("score", env._error))):
            profile = one()
        t = tick()
        env.reset(env.ids)
        reset = tick()-t
        t = tick()
        save(dest/"dry.pt", trial.learner.state())
        out = dict(n=n, init_s=init, rate=3*n*24/seconds, rows=rows, synchronized_s=times,
                   profile=profile, reset_s=reset, save_s=tick()-t, **memory())
        write_json(dest/"profile.json", out)
        print(n, out["rate"], times, memory(), flush=True)
        return out


def main(folder):
    folder.mkdir()
    t = tick()
    result = dict(archived=archived(), device=torch.cuda.get_device_name())
    write_json(folder/"rescore.json", result)
    stats = []
    for n in (64, 128, 256, 512):
        stats.append(scan(folder, n))
        gc.collect()
        torch.cuda.empty_cache()
    write_json(folder/"bench.json", dict(scan=stats, seconds=tick()-t))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
