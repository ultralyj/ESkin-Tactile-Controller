"""3.3.12-P9. Offline pose-error diagnosis for the closed point-only panel.

A synthetic pose is a geometry check at an observed frame, not a rollout.
Neither the policy nor any selection or training job consumes this file.
"""
from pathlib import Path
import json
import sys

import numpy as np
import torch

from tacdex.cloud import errors, transform
from harbor.pointgoal.evaluation import _angle_deg
from .night_ledger import digest, read
from .transport_gate_points import AGE


OPTIONS = ("actual", "xy", "z", "rotation", "xyz", "xy_rotation", "exact")


def snapshots(points, goal_points, center, rotation, goal, orientation):
    xy = torch.cat((goal[:, :2], center[:, 2:]), 1)
    z = torch.cat((center[:, :2], goal[:, 2:]), 1)
    scenarios = ((center, rotation), (xy, rotation), (z, rotation), (center, orientation),
                 (goal, rotation), (xy, orientation), (goal, orientation))
    return {name: errors(transform(points, pos, rot), goal_points, .1)[0].numpy()
            for name, (pos, rot) in zip(OPTIONS, scenarios, strict=True)}


def best_tick(impulses, height, error, pos, switch, bad):
    """Nearest surface on a valid 25-sample support window after real motion."""
    end = len(height) if bad < 0 else bad
    if switch < 1 or switch >= end or end > len(height):
        return None
    side = impulses[:end, :2] + impulses[:end, 2:4]
    ok = (side[:, :, 0] > 2e-5).all(1) & (side[:, :, 1] > 0).all(1) & (height[:end] > .05)
    valid = np.convolve(ok.astype(int), np.ones(25, int), "full")[:end] == 25
    valid[:switch] = False
    valid &= np.linalg.norm(pos[:end, :2] - pos[switch-1, :2], axis=1) > .005
    chosen = np.flatnonzero(valid)
    if not len(chosen):
        return None
    return int(chosen[error[chosen].argmin()])


def diagnostics(rows):
    if not rows:
        return dict(n=0)
    def median(name):
        return float(np.median([r[name] for r in rows]))
    return dict(n=len(rows), ids=[r["case"] for r in rows],
                abs_height_m=median("abs_height_m"), signed_height_m=median("signed_height_m"),
                below=sum(r["signed_height_m"] < 0 for r in rows),
                horizontal_m=median("horizontal_m"), angle_deg=median("angle_deg"),
                score_m={name: median(name) for name in OPTIONS},
                below_2cm={name: sum(r[name]<.02 for r in rows) for name in OPTIONS})


def classify(path, key, info, audit):
    trace = path/(key+".npz")
    clocks = info["support"][key]["ticks"]
    facts = info["timing"][key]
    if digest(trace) != facts["trace_sha"]:
        raise ValueError("Changed panel")
    fields = ("scoring_points", "scoring_goal", "goal", "rotation", "task", "steps",
              "box_pose_50hz", "height_m", "qpos", "error_m", "armor_impulse_Ns")
    with np.load(trace) as z:
        doc = {k: z[k] for k in fields}
    selected = []
    for j in facts["moving"]:
        age = clocks["trigger"][j]
        if doc["task"][j] != "Air" or age < 0:
            continue
        stop = int(doc["steps"][j])
        fs = [doc[f][:stop, j] for f in ("armor_impulse_Ns", "height_m", "error_m", "qpos")]
        t = best_tick(*fs, age+AGE, clocks["bad"][j])
        if t is not None:
            selected.append((j, t))
    if not selected:
        return dict(all=dict(n=0), half=dict(n=0), matched=dict(n=0), rows=[])
    ids, ticks = np.array(selected).T
    box = doc["box_pose_50hz"][ticks, ids]
    goal = doc["goal"][ids]
    orientation = doc["rotation"][ids]
    rot = box[:, 3:].reshape(-1, 3, 3)
    pack = (doc["scoring_points"][ids], doc["scoring_goal"][ids], box[:, :3], rot, goal, orientation)
    result = snapshots(*(torch.from_numpy(x).double() for x in pack))
    deviation = np.abs(doc["error_m"][ticks, ids] - result["actual"])
    if not all(np.isfinite(x).all() for x in result.values()) or (deviation>2.e-5).any() or (result["exact"]>1.e-6).any():
        raise ValueError("Surface score or coordinate frame differs from original")
    rows = []
    for i, (j, t) in enumerate(selected):
        gap = box[i, :3]-goal[i]
        rows.append(dict(case=int(j), frame=t, half=j in audit["half"],
                         credited_half=j in audit["credit"]["robust_half"],
                         signed_height_m=float(gap[2]), abs_height_m=abs(float(gap[2])),
                         horizontal_m=float(np.linalg.norm(gap[:2])),
                         angle_deg=_angle_deg(rot[i], orientation[i], "box"),
                         **{k:float(v[i]) for k,v in result.items()}))
    return dict(all=diagnostics(rows), half=diagnostics([r for r in rows if r["half"]]),
                matched=diagnostics([r for r in rows if r["credited_half"]]),
                score_check_m=float(deviation.max()), rows=rows)


def study(root):
    path = root/"bc10"
    audit = read(root/"bc10-recheck.json")
    info = read(path/"result.json")
    if (audit["source"] != digest(path/"result.json") or info["test"]!="sealed"
            or read(root/"bc10-end.json")["stage"]!="finished"):
        raise ValueError("Run independent audit first")
    results = {}
    for key, data in audit["results"].items():
        if "credit" in data:
            results[key] = classify(path, key, info, data)
            print(key, results[key]["all"])
    obj = dict(version="3.3.12-P9.1", test="sealed", role="offline_geometry_only",
               training=False, audit=digest(root/"bc10-recheck.json"), code=digest(Path(__file__)),
               results=results)
    with (root/"transport-residuals.json").open("x", encoding="utf8") as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False, indent=2)


if __name__ == "__main__":
    torch.set_num_threads(2)
    study(Path(sys.argv[1]))
