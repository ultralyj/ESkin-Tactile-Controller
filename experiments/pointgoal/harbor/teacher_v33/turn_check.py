"""3.3.2-R2. Direct closed-loop turn decisions on a new, stratified 96-scene batch."""
import gc
from copy import deepcopy
import sys
from unittest.mock import patch

import numpy as np
import torch

from . import panel
from .approach import design
from .evidence import read, save
from .hold import Hold
from .learn import HOLDOUT
from .night import Run
from .rank_check import analyze, gather, load_models, PANEL_SEEDS, STREAMS
from .ranker import ARCHIVE
from .turn import Window
from .capacity import reserve

VERSION = "3.3.2-R2"
LABELS = ("F", "Frepeat", "fixed2", "first", "second", "region")


def blocks(pools):
    width = panel.N//len(LABELS)
    for folder, rows in pools.items():
        for start in range(0, len(rows), width):
            yield folder, start, rows[start:start+width]


def shared_noop(rows):
    """Attribution only. Primary pass/fail still uses separately rolled policies."""
    copy = deepcopy(rows)
    for r in copy:
        for tag in ("first", "second", "fixed2", "region"):
            if not r["choices"][tag]:
                r["scores"][tag] = dict(r["scores"]["F"])
    return copy


def score_decisions(path, w, count, width=len(LABELS)):
    with np.load(path.with_suffix(".npz")) as z:
        steps, mask, gates = z["steps"], z["ready"], z["audit"][:, :, 22]
    at = w.at.cpu().numpy()
    choices = w.choices.cpu().numpy().copy()
    choices[at >= steps] = 0
    for i in range(count):
        fired = np.flatnonzero(mask[:steps[i], i])
        live = np.flatnonzero(gates[:steps[i], i] > .5)
        expected = [int(at[i])] if 0 <= at[i] < steps[i] else []
        if (fired.tolist() != expected or choices[i] not in (0, 2) or
                live[:1].tolist() != (expected if choices[i] else [])):
            raise ValueError("Untracked command or second decision")
    return choices.reshape(-1, width).tolist()


@torch.inference_mode()
def verify(run, model_job, pool):
    src = run.root/pool
    sample = read(src/"sample.json")
    if sample["split"] != "policy" or sample["counts"] != HOLDOUT:
        raise ValueError("Not a policy check")
    models, fit = load_models(run.root/model_job, "cuda", VERSION)
    if fit["info"]["allowed"] != [False, True, False, False, False]:
        raise ValueError("Turn check only supports approved pivot holds")
    dest = run.root/run.name
    dest.mkdir()
    run.archive(ARCHIVE + ["turn.py", "turn_data.py", "turn_check.py", "rank_check.py", "capacity.py"])
    save(dest/"frozen.json", dict(version=VERSION, models=[v["sha"] for v in fit["results"].values()],
        pool=pool, labels=LABELS, streams=STREAMS, sample=sample, test="sealed"))
    reps = [[], []]
    for folder, start, rows in blocks(sample["pools"]):
        path = src/folder
        starts = read(path/"states.json")
        seed = read(path/"spec.json")["seed"]
        if (seed in fit["info"]["pools"] or seed not in [PANEL_SEEDS[pool]+100*i for i in range(4)]
                or any(r["seed"] != seed for r in rows)):
            raise ValueError("Policy data overlap")
        for r in rows:
            first = starts[r["index"]]
            if (first["stage"] == "late" or first["source"] != r["source"] or
                    first["age"] != r["age"]):
                raise ValueError("Replay must start at the first support")
        ids = [p["index"] for p in rows for _ in LABELS]
        if not ids or len(ids) > panel.N:
            raise ValueError("Invalid replay batch")
        with reserve():
            replay = panel.Replay(path, len(ids))
        for rep, stream in enumerate(STREAMS):
            run.status(stage="turn_policy_eval", pool=folder, first_row=start, repetition=rep, n=len(rows))
            out = dest/f"{folder}-{start}-{rep}"
            device = replay.env.ids.device
            width = len(LABELS)
            w = Window(replay.env.ids)
            bad = torch.zeros_like(replay.env.ids, dtype=torch.bool)
            def decide(x):
                choices = torch.zeros_like(w.at)
                choices[2::width] = 2
                # Same actuator and trigger. Separate the fixed R3 guard from learned ranking.
                choices[5::width] = torch.where(design(x[5::width])[1], 2, 0)
                for i, net in enumerate(models, 3):
                    values = net.rank(x[i::width])
                    bad[i::width] |= ~torch.isfinite(values).all(1)
                    choices[i::width] = torch.where(values[:, 1] >= net.cut, 2, 0)
                return choices
            def select(c, obs, t):
                return w.act(c, obs, decide)
            replay.noise = None
            replay.noise = panel.clouds(replay.static["size"].to(device), seed+stream)
            with patch.object(panel, "Control32", Hold):
                scores, _ = replay.play(ids, select, out, run.check)
            if replay.env.p.history_t.any():
                raise ValueError("Physics buffer overflow during turn check")
            if bad.any() or not torch.isfinite(w.x).all():
                raise ValueError("Nonfinite inputs or model")
            plan = score_decisions(out, w, len(ids))
            batch = gather(out, scores, plan, rows, replay.env.p.arm_q, LABELS)
            save(dest/f"{folder}-{start}-{rep}-audit.json", batch)
            reps[rep].extend(batch)
        del replay
        gc.collect()
        torch.cuda.empty_cache()
    result = analyze(reps, LABELS)
    shared = analyze([shared_noop(r) for r in reps], LABELS)
    for j, rows in enumerate(reps):
        save(dest/f"results-{j}.json", rows)
    save(dest/"result.json", dict(version=VERSION, model_job=model_job, pool=pool,
             recipe=fit["info"].get("recipe", "dense"),
             diagnostic_share_noop=shared, test="sealed", **result))
    return "policy_gate_passed" if result["passed"] else "policy_gate_failed"


if __name__ == "__main__":
    root, job, model, pool = sys.argv[1:]
    Run(root, job, 3300).execute(verify, model, pool)
