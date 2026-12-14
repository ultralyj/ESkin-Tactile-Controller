"""3.3.4. Paired checks for a bounded pivot with post-loss deceleration.

Every response, even on prefiltered training rows, is rerolled from the
first support. Old actuator labels and future outcome times are never inputs.
"""
import gc
from pathlib import Path
import sys

import numpy as np
import torch

from harbor.pointgoal.core import sha
from . import brake, panel
from .capacity import reserve
from .evidence import read, save, physical, HAZARDS
from .learn import load, save as save_weights
from .night import Run
from .pilot import initial_rows
from .pool import ROLES
from .stress import SurfaceStreams
from .turn import NAMES, Window
from .turn_check import score_decisions


ARMS = ("F", "Frepeat", "bounded")
TRAIN = {"batch00": ("turn00b", 431303, 620000), "additional01": ("turn01", 432303, 621000)}
CHECK = {"motion03": (4473297, 630000), "motion04": (4473397, 631000)}
CODE = ["brake.py", "hold.py", "policy.py", "turn.py", "turn_check.py", "panel.py",
        "bounded_study.py", "night.py", "capacity.py", "stress.py", "evidence.py", "pilot.py"]
ARCHIVE = CODE+["PLAN.md"]


def hashes():
    return {name:sha(Path(__file__).with_name(name)) for name in CODE}


def sample(root, pool):
    folder = root/pool
    spec = read(folder/"spec.json")
    indices = initial_rows(folder, None)
    if pool in TRAIN:
        name, seed, stream = TRAIN[pool]
        old = root/name
        doc = read(old/"spec-turn.json")
        if (doc["seed"] != seed or doc["names"] != list(NAMES)
                or doc["indices"] != indices or doc["njmax"] != 512
                or doc["window_sha"] != sha(Path(__file__).with_name("turn.py"))
                or read(old/"summary.json")["tensor_sha"] != sha(old/"trigger.pt")):
            raise ValueError("Expected the original training turn observations")
        # Only the training set may be screened. Selector sees only the new on-policy x.
        x = load(old/"trigger.pt")
        if x["indices"] != indices:
            raise ValueError("Incorrect cached training identities")
        keep = (x["at"] >= 0) & brake.permitted(x["x"])
        indices = [i for i,ok in zip(indices, keep.tolist(), strict=True) if ok]
        role = "train"
    else:
        seed, stream = CHECK[pool]
        if ROLES[pool] != (seed, "verification"):
            raise ValueError("Not an independent verification seed")
        role = "verification"
    if (not indices or spec["seed"] != seed or spec["policy"] != sha(Path(__file__).with_name("policy.py"))
            or spec["module"] != sha(Path(panel.__file__))):
        raise ValueError("Incompatible study or empty training subset")
    return indices, seed, stream, role


def info(f, repeat, y, chosen, response, brake_info):
    """Full-episode event comparison. Require both references to fail for a rescue."""
    added = [k for k in HAZARDS if y[k] and not f[k]]
    if f["changed"] or repeat["changed"] or (not chosen and (y["changed"] or brake_info)):
        raise ValueError("Changed reference or unrequested intervention")
    actual = bool(chosen == 2 and y["arm_changed"] and response and response["ok"])
    sham = f["clean_carry"] != repeat["clean_carry"] or f["success"] != repeat["success"]
    lost = ((f["clean_carry"] and not y["clean_carry"]) or (f["success"] and not y["success"]))
    win = bool(actual and y["clean_carry"] and not f["success"] and not repeat["success"]
               and not (added or lost or sham or brake_info))
    return dict(action=chosen, presented=bool(chosen), actual=actual, response=response,
                reference=f["clean_carry"], control=repeat["clean_carry"], outcome=y["clean_carry"],
                base_hit=f["success"], hit=y["success"], new_events=added, lost=lost, sham=sham,
                tip=y["tipped"], brake=brake_info, win=win,
                dropped=[f["dropped"],y["dropped"]])


def eligible(row, n):
    if len(row["trials"]) != n:
        raise ValueError("Missing paired trials")
    return (row["stage"] != "stable" and sum(r["win"] for r in row["trials"]) == n)


def robust(row, verification):
    if len(row["trials"]) != 8 or row["stage"] == "stable":
        return False
    return (sum(y["win"] for y in row["trials"]) >= (8 if verification else 6)
            and all(not (y["new_events"] or y["lost"] or y["sham"]) for y in row["trials"]))


def summarize(rows):
    if len(set(r["source"] for r in rows)) != len(rows) or not rows:
        raise ValueError("Missing or duplicated paired scenes")
    trials = [y for r in rows for y in r["trials"]]
    def sources(fn):
        return sorted(r["source"] for r in rows if any(fn(y) for y in r["trials"]))
    return dict(n=len(rows), repetitions=len(rows[0]["trials"]),
                clean=[sum(y[k] for y in trials) for k in ("reference","control","outcome")],
                chosen=sum(y["presented"] for y in trials), actual=sum(y["actual"] for y in trials),
                wins=sum(y["win"] for y in trials), brakes=sum(y["brake"] is not None for y in trials),
                lost=sources(lambda y:y["lost"]), raw_events=sources(lambda y:y["new_events"]),
                active_lost=sources(lambda y:y["lost"] and y["presented"]),
                active_events=sources(lambda y:y["new_events"] and y["presented"]),
                active_tips=sources(lambda y:"tipped" in y["new_events"] and y["presented"]),
                sham=sources(lambda y:y["sham"]))


@torch.inference_mode()
def roll(run, folder, pool, indices, reps, stream, tag, choose_sources=None, features=False):
    """Common future surfaces within each triple. Two or eight separate stream rows per source."""
    width = len(ARMS)
    chunk = panel.N//(width*reps)
    outputs, inputs = [], []
    for start in range(0, len(indices), chunk):
        block = indices[start:start+chunk]
        ids = np.repeat(block, width*reps)
        seed = stream+start//chunk
        run.status(stage="paired_"+tag, pool=pool, block=start, planned=len(indices), stream=seed,
                   lanes=len(ids), repeats=reps)
        with reserve():
            replay = panel.Replay(run.root/pool, len(ids))
        env = replay.env
        states = [replay.rows[i] for i in block]
        src = env.ids.new_tensor([r["source"] for r in states]).repeat_interleave(reps)
        if any(r["stage"] == "late" for r in states):
            raise ValueError("Late snapshot in causal run")
        replay.noise = None
        replay.noise = SurfaceStreams(replay, src, width, seed)
        allow = torch.ones_like(src, dtype=torch.bool)
        if choose_sources is not None:
            allow = env.ids.new_tensor([r["source"] in choose_sources for r in states]).bool()
            allow = allow.repeat_interleave(reps)
        can = torch.zeros_like(env.ids, dtype=torch.bool)
        can[2::3] = allow
        window = Window(env.ids)
        def decide(x):
            return torch.where(can & brake.permitted(x), 2, 0)
        def choose(c, obs, t):
            return window.act(c, obs, decide)
        out = folder/f"{tag}-{start}"
        with brake.controller():
            scores, _ = replay.play(ids, choose, out, run.check)
        if env.p.history_t.any() or not torch.isfinite(window.x).all():
            raise ValueError("Physics or input error")
        decisions = score_decisions(out, window, len(ids), width)
        path = out.with_suffix(".npz")
        proof = brake.proof(path)
        with np.load(path) as z:
            arrays = tuple(z[k] for k in ("ctrl","qpos","branch_frame","steps","source"))
            delta = z["delta"]
        if features:
            inputs.append(window.x[2::width].reshape(len(block),reps,-1).cpu())
        for i,r in enumerate(states):
            trial = []
            for j in range(reps):
                trio = i*reps+j
                f = trio*width
                y = f+2
                if (decisions[trio][:2] != [0,0] or
                        any(s["source"] != r["source"] or s["age"] != r["age"] for s in scores[f:f+3])):
                    raise ValueError("Paired row identity changed")
                choice = decisions[trio][2]
                response = physical(*arrays, f, y, env.p.arm_q, delta) if choice else None
                t = info(*scores[f:f+3],choice,response,proof[y])
                t.update(draw=j, stream=seed, stream_row=trio, file=path.name, lane=y)
                trial.append(t)
            outputs.append(dict(source=r["source"], stage=r["stage"], index=r["index"], age=r["age"], trials=trial))
        del choose, decide, replay, env, window, arrays, delta
        gc.collect()
        torch.cuda.empty_cache()
        save(folder/f"{tag}.json", outputs)
    return outputs, torch.cat(inputs) if features else None


def study(run, pool):
    root = run.root
    if not all(read(root/name/"result.json")["passed"] for name in ("fault03","fault04")):
        raise ValueError("Unresolved brake diagnostic")
    ids, seed, stream, role = sample(root,pool)
    if role != "train":
        raise ValueError("Use the separate declared verification runner")
    folder = root/run.name
    folder.mkdir()
    run.archive(ARCHIVE)
    save(folder/"protocol.json", dict(version=brake.VERSION, pool=pool, role=role, seed=seed,
          stream=stream, indices=ids, source_hashes=hashes(), names=NAMES, test="sealed"))
    pairs, inputs = roll(run, folder, pool, ids, 2, stream, "screen", features=True)
    summary = summarize(pairs)
    save_weights(folder/"x.pt", inputs)
    selected = [r["index"] for r in pairs if eligible(r,2)]
    save(folder/"screen-summary.json", dict(**summary, selected=selected))
    if summary["active_tips"] or not selected:
        return "screen_failed"
    more, _ = roll(run,folder,pool,selected,8,stream+100,"stress")
    stress = summarize(more)
    wins = [r["index"] for r in more if robust(r,False)]
    result = dict(version=brake.VERSION, pool=pool, seed=seed, positive=wins, screen=summary, stress=stress,
                  screen_sha=sha(folder/"screen.json"), stress_sha=sha(folder/"stress.json"),
                  tensor_sha=sha(folder/"x.pt"), test="sealed", ppo_updates=0, supervised_updates=0)
    save(folder/"result.json", result)
    return "training_responses_checked" if wins and not stress["active_tips"] else "stress_failed"


if __name__ == "__main__":
    root, job, pool = sys.argv[1:]
    Run(root, job, 2400).execute(study,pool)
