"""3.3.4. Training-only audit of a tip after the pivot had already disengaged."""
import sys

import numpy as np
import torch

from . import brake, panel
from .capacity import reserve
from .evidence import read, save
from .night import Run
from .stress import SurfaceStreams
from .turn import Window


NAMES = ("F", "old_fault_control", "park", "bounded_park")
STREAM = 610441


def summarize(file, scores, decisions, brakes):
    result = {}
    with np.load(file) as z:
        a, q, steps, dropped, chassis, tips = (z[k] for k in (
            "audit", "qpos", "steps", "dropped", "chassis_hit_50hz", "tipped"))
    for k,name in enumerate(NAMES):
        records = []
        for j in range(k, len(scores), len(NAMES)):
            entry = scores[j]
            stop = int(steps[j])
            br = brakes[j]
            def first(flags):
                hits = np.flatnonzero(flags[:stop,j])
                return int(hits[0]) if len(hits) else None
            drop = first(dropped)
            item = dict(stream=j//len(NAMES), decision=decisions[j], drop=drop,
                        chassis=first(chassis), tip=first(tips), clean=entry["clean_carry"],
                        wrist=entry["wrist"], changed=entry["changed"], brake=br)
            if drop is not None:
                xy = q[drop:stop,j,:2]
                item.update(post_drop_path_m=float(np.linalg.norm(np.diff(xy,axis=0),axis=1).sum()),
                            max_command=float(np.abs(a[drop:stop,j,6:8]).max()))
            records.append(item)
        travel=[r["post_drop_path_m"] for r in records if r["drop"] is not None]
        result[name] = dict(n=len(records), engaged=sum(r["decision"]>0 for r in records),
                braked=sum(r["brake"] is not None for r in records), drop=len(travel),
                chassis=sum(r["chassis"] is not None for r in records), wrist=sum(r["wrist"] for r in records),
                tips=sum(r["tip"] is not None for r in records),
                median_path_m=float(np.median(travel)) if travel else None, cases=records)
    return result


@torch.inference_mode()
def test(run):
    old = run.root/"turn01"
    row, = [r for r in read(old/"records.json") if r["source"] == 239]
    if row["seed"] != 432303 or row["tip"] != [False, False, True]:
        raise ValueError("Expected the original training failure")
    folder = run.root/run.name
    folder.mkdir()
    run.archive(["fault_case.py", "brake.py", "turn.py", "hold.py", "policy.py", "panel.py",
                 "capacity.py", "night.py", "stress.py", "PLAN.md"])
    original = run.name == "fault03"
    repetitions = 96 if original else 16
    count = repetitions*len(NAMES)
    with reserve():
        replay = panel.Replay(run.root/"additional01", count)
    indices = [row["index"]]*count
    slots = replay.env.ids % len(NAMES)
    source = slots.new_full((repetitions,), row["source"])
    if not original:
        replay.noise = SurfaceStreams(replay, source, len(NAMES), STREAM)
    window = Window(replay.env.ids)
    save(folder/"protocol.json", dict(version=brake.VERSION, source=row, names=NAMES,
                                     repetitions=repetitions, common_cloud=original,
                                     stream=read(run.root/"additional01"/"spec.json")["sample_seed"]
                                     if original else STREAM, test="sealed"))
    run.status(stage="brake_diagnostic", source=row["source"], lanes=count)
    def decide(x):
        return torch.where((slots==1) | (slots==2) | ((slots==3) & brake.permitted(x)), 2, 0)
    def choose(c, obs, t):
        if t == 0:
            c.enabled = slots >= 2
        return window.act(c, obs, decide)
    with brake.controller():
        scores, _ = replay.play(indices, choose, folder/"replay", run.check)
    if replay.env.p.history_t.any():
        raise ValueError("Overflow")
    path = folder/"replay.npz"
    responses = brake.proof(path, slots.cpu().numpy() < 2)
    report = summarize(path, scores, window.choices.cpu().tolist(), responses)
    passed = (not report["bounded_park"]["engaged"] and report["park"]["braked"] > 0
              and not any(report[name]["tips"] for name in ("park", "bounded_park")))
    save(folder/"result.json", dict(version=brake.VERSION, outcomes=report, passed=passed,
                                     test="sealed", training_updates=0))
    return "brake_checked" if passed else "brake_needs_review"


if __name__ == "__main__":
    root, name = sys.argv[1:]
    Run(root, name, 700).execute(test)
