"""3.3.2-R2. Check deferred timing and record pre-turn decision features, training pools only."""
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from harbor.pointgoal.core import sha
from . import panel
from .evidence import read, save
from .hold import Hold
from .learn import save as save_weights
from .night import Run
from .pilot import initial_rows, validate_servo
from .pool import ROLES
from .turn import Window, NAMES
from .capacity import reserve, NCONSTRAINT


@torch.inference_mode()
def capture(run, pool):
    expected = (431303, "train") if pool == "batch00" else ROLES[pool]
    src = run.root/pool
    if expected[1] != "train" or read(src/"spec.json")["seed"] != expected[0]:
        raise ValueError("Need a training-only pool")
    order = initial_rows(src, None)
    dest = run.root/run.name
    dest.mkdir()
    run.archive(["turn.py", "turn_capture.py", "hold.py", "policy.py", "panel.py", "pilot.py",
                 "night.py", "evidence.py", "pool.py", "capacity.py"])
    save(dest/"spec-turn.json", dict(version="3.3.2-R2", pool=pool, seed=expected[0],
         indices=order, roles=["F", "early2", "deferred2"], names=NAMES, test="sealed", njmax=NCONSTRAINT,
         hold_sha=sha(Path(__file__).with_name("hold.py")), window_sha=sha(Path(__file__).with_name("turn.py"))))
    run.status(stage="timing_parity", rows=len(order))
    with reserve():
        replay = panel.Replay(src, panel.N)
    features, times, records = [], [], []
    for start in range(0, len(order), 170):
        run.status(block=start)
        keys = order[start:start+170]
        ids = np.repeat(keys, 3)
        env = replay.env
        w = Window(env.ids)
        role = env.ids%3
        role[len(ids):] = 0
        chosen = torch.where(role == 0, 0, 2)
        def select(c, obs, t):
            first = c.ready_mask & ~w.armed
            ready = w.watch(c, obs)
            c.ready_mask = torch.where(role == 2, ready, first)
            return chosen
        file = dest/f"trace-{start}"
        with patch.object(panel, "Control32", Hold):
            scores, _ = replay.play(ids, select, file, run.check)
        if env.p.history_t.any():
            raise RuntimeError("Constraint or contact overflow, including inactive lanes")
        servo = validate_servo(file.with_suffix(".npz"), env.p.arm_q, 3)
        with np.load(file.with_suffix(".npz")) as z:
            steps, gates, ready = z["steps"], z["audit"][:, :, 22], z["ready"]
        at = w.at[:len(ids)].cpu().numpy().copy()
        at[at >= steps] = -1
        if not torch.isfinite(w.x).all():
            raise ValueError("Invalid turn observations")
        features.append(w.x[:len(ids):3].cpu())
        times.append(torch.from_numpy(at[::3].copy()))
        for j, ix in enumerate(keys):
            f, a, b = 3*j, 3*j+1, 3*j+2
            if scores[f]["changed"] or any(scores[i]["source"] != replay.rows[ix]["source"]
                                           for i in (f, a, b)):
                raise ValueError("Mismatched scene or baseline change")
            for slot in (a, b):
                first = np.flatnonzero(gates[:steps[slot], slot] > .5)
                if int(first[0] if len(first) else -1) != at[slot]:
                    raise ValueError("Deferred opportunity differs from physical activation")
            calls = np.flatnonzero(ready[:steps[b], b])
            if calls.tolist() != ([int(at[b])] if at[b] >= 0 else []):
                raise ValueError("Not a single causal decision")
            entry = dict(index=ix, source=scores[f]["source"], seed=expected[0], age=scores[f]["age"],
                         trigger=at[f:b+1].tolist(), clean=[scores[i]["clean_carry"] for i in (f, a, b)],
                         changed=[bool(servo[i] and servo[i]["ok"]) for i in (f, a, b)],
                         tip=[scores[i]["tipped"] for i in (f, a, b)],
                         gain=bool(scores[b]["clean_carry"] and not scores[f]["success"] and
                                   servo[b] and servo[b]["ok"]))
            records.append(entry)
        save(dest/"records.json", records)
    observed = torch.cat(times)
    x = torch.cat(features)
    if len(order) != len(x) or len(set(r["source"] for r in records)) != len(order):
        raise ValueError("Duplicate or missing source")
    save_weights(dest/"trigger.pt", dict(x=x, at=observed, indices=order))
    new_tips = [r["source"] for r in records if any(r["tip"][i] and r["changed"][i]
                and not r["tip"][0] for i in (1, 2))]
    report = dict(version="3.3.2-R2", seed=expected[0], source=pool, n=len(order),
                  observed=int((observed >= 0).sum()), gains=sum(r["gain"] for r in records),
                  clean=[sum(r["clean"][j] for r in records) for j in range(3)],
                  changed=[sum(r["changed"][j] for r in records) for j in range(3)],
                  changed_outcomes=sum(r["clean"][1] != r["clean"][2] for r in records),
                  new_tips=new_tips, tensor_sha=sha(dest/"trigger.pt"), test="sealed", updates=0)
    save(dest/"summary.json", report)
    return "timing_review" if new_tips or report["gains"] < 12 else "timing_verified"


if __name__ == "__main__":
    root, job, pool = sys.argv[1:]
    Run(root, job, 1700).execute(capture, pool)
