"""3.3.2. Reconcile paired action evidence before reading supervision.

The development observations never enter the fit. The input whitelist below
is identical in offline examples, paired replay and a ground-start controller.
"""
from pathlib import Path

import torch

from harbor.pointgoal.core import sha
from harbor.teacher22.edge_control import WEIGHTS
from .evidence import MIN_TRAIN, MIN_VALID, judge, read
from .learn import load
from .motion_gate import manifest, protocol
from .stress_audit import stream_ids

VERSION = "3.3.2"
INPUTS = ("context", "geometry", "teacher")
FEATURE_NAMES = (
    "park_distance_m", "abs_steering_rad", "abs_heading_rad", "abs_finish_turn_rad",
    "reverse", "signed_turn_product", "steering_rad", "heading_rad",
    "lateral_to_park_m", "forward_to_park_m", "goal_delta_z_m", "goal_xy_m",
    "box_width_m", "box_depth_m", "box_height_m", "goal_axis_tilt", "side_bias_m",
    "min_normal_over_weight", "normal_imbalance_over_weight", "relative_speed_min_m_s",
    "tip_relative_z_m", "height_change_100ms_m", "roll_slope", "height_change_380ms_m",
)


def features(obs, history):
    """Current geometry and 0.4 s history. No scene ID, future outcome or failure clock."""
    ctx, g, truth = (obs[name] for name in INPUTS)
    distance, steer, reverse, heading = ctx[:, 28:32].unbind(1)
    finish = heading-steer
    beta = torch.atan2(finish.sin(), finish.cos())
    target = g[:, 33:36]-g[:, :3]
    normal = truth[:, 17:19]
    goal_axes = g[:, 39:57].reshape(-1, 3, 6)
    tilt = (1.-goal_axes[:, :, 2].amax(1)).clamp_min(0.).sqrt()
    height = history[:, -1, 6]
    return torch.stack((
        distance, steer.abs(), heading.abs(), beta.abs(), reverse, steer*heading,
        steer, heading, distance*steer.sin().abs(), distance*steer.cos(),
        target[:, 2], target[:, :2].norm(dim=1),
        g[:, 3], g[:, 4], g[:, 5], tilt, g[:, 0].abs(),
        normal.amin(1), (normal[:, 0]-normal[:, 1]).abs(), truth[:, 19:21].amin(1),
        height, height-history[:, -6, 6], history[:, -1, 8].abs()/3., height-history[:, 0, 6],
    ), 1)


def source_features(folder):
    bank = load(folder/"bank.pt")
    history = load(folder/"features.pt")
    x = features({name: bank["obs."+name] for name in INPUTS}, history)
    if x.shape != (len(read(folder/"states.json")), len(FEATURE_NAMES)) or not torch.isfinite(x).all():
        raise ValueError("Missing or invalid first-support features")
    return x


def permissions(root, gate_name):
    """Rebuild the split, labels, masks and the two original independent decisions."""
    gate = root/gate_name
    result = read(gate/"result.json")
    if (not result["passed"] or result["teacher"] != "303-F" or result["version"] != VERSION
            or result["hold_sha"] != sha(Path(__file__).with_name("hold.py"))
            or result["labels_sha"] != sha(gate/"training.json")):
        raise ValueError("Action check missing or modified")
    names = result["train_jobs"]
    independent = result["validation_job"]
    excluded, confirmation_streams = protocol(root, independent)
    blocked = excluded | {k for job in names for k in read(root/job/"summary.json")["blocked"]}
    if (sorted(blocked) != result["blocked"] or not blocked <= set(range(1, 6))
            or set(read(root/independent/"summary.json")["blocked"])-blocked):
        raise ValueError("Action mask changed")
    jobs = [*names, independent]
    if stream_ids(root, jobs, confirmation_streams) != read(gate/"streams.json"):
        raise ValueError("Inconsistent stream registration")
    for job in jobs:
        proof = read(gate/(job+"-physical.json"))
        if (proof["summary_sha"] != sha(root/(job+"_stress")/"summary.json")
                or set(proof["tipped"])-blocked or len(proof["physical"]) != proof["gains"]
                or not all(r["ok"] for r in proof["physical"])):
            raise ValueError("Unverified perturbation results")
    data = [row for job in names for row in manifest(root, job, blocked, False)]
    held = manifest(root, independent, blocked, True)
    if (not data or not held or data != read(gate/"training.json") or
            len(data) != result["train_rows"] or len(held) != result["validation_rows"]):
        raise ValueError("Missing labels")
    all_rows = data + held
    seeds = {r["seed"] for r in data}
    if (len({(r["seed"], r["source"]) for r in all_rows}) != len(all_rows) or
            seeds & {r["seed"] for r in held}):
        raise ValueError("Duplicate training scene or overlap with independent data")
    for folder in {r["pool"] for r in all_rows}:
        spec = read(root/folder/"spec.json")
        if spec["weights"] != WEIGHTS["303"] or spec["module"] != sha(Path(__file__).with_name("panel.py")):
            raise ValueError("Changed simulator interface or baseline")
    confirmed = gate/"confirmation"
    frozen = read(confirmed/"frozen.json")
    if frozen["picks"] != held or tuple(frozen["streams"]) != confirmation_streams:
        raise ValueError("Independent actions or streams changed")
    validation = judge(held, [read(confirmed/f"scored-{i}.json") for i in range(2)])
    if (not validation["passed"] or len(set(validation["gains"])) < MIN_VALID or
            validation != result["confirmation"]):
        raise ValueError("Independent action condition failed")
    n = sum(bool(r["valid"]) for r in data)
    if n < MIN_TRAIN or n != result["n_positive"]:
        raise ValueError("Too few verified training scenes")
    return data, blocked


def outcomes(row, valid):
    """Multi-label rescue targets, per-option adverse outcomes, then baseline success."""
    variants = row["actions"]
    anchor = row["stage"] == "stable" or any(y["hit"] for y in variants[0]["repeats"])
    if row["stage"] == "stable" and valid:
        raise ValueError("Stable case labeled as rescue")
    truth = [int(j in valid) for j in range(1, 6)]
    adverse = []
    for j in range(1, 6):
        if j >= len(variants):
            if j in valid:
                raise ValueError("Unprobed option given a positive label")
            adverse.append(0)
            continue
        repeats = zip(variants[0]["repeats"], variants[j]["repeats"], strict=True)
        harm = any(y["added"] or y["lost"] or (f["hit"] and not y["hit"]) for f, y in repeats)
        if truth[j-1] and (harm or not variants[j]["repeated"]):
            raise ValueError("Positive target without two safe paired wins")
        adverse.append(int(harm))
    return truth + adverse + [int(anchor)]


def training_tensors(root, gate_name):
    rows, blocked = permissions(root, gate_name)
    lookup = {name: source_features(root/name) for name in {r["pool"] for r in rows}}
    jobs = {name: read(root/name/"pairs.json") for name in {r["job"] for r in rows}}
    widths = {name:len(read(root/name/"design.json")["names"]) for name in jobs}
    pairs = {(name, r["index"]): (i, r) for name, rr in jobs.items() for i, r in enumerate(rr)}
    servo = {}
    inputs, labels, ids = [], [], []
    for row in rows:
        name, index = row["job"], row["index"]
        i, r = pairs[name, index]
        width = widths[name]
        block = 512//width
        if (len(r["actions"]) != width or not set(range(width, 6)) <= blocked):
            raise ValueError("Missing action in a training scene")
        if r["source"] != row["source"] or r["age"] != row["age"] or r["stage"] == "late":
            raise ValueError("Ineligible first-support label")
        for action in row["valid"]:
            for rep in (0, 1):
                path = root/name/f"servo-{i//block*block}-{rep}.json"
                if path not in servo:
                    servo[path] = read(path)
                proof = servo[path][width*(i%block)+action]
                if not proof or not proof["ok"] or min(proof[k] for k in (
                        "servo_rad", "joint_rad", "shadow_rad")) <= 1e-5:
                    raise ValueError("Positive action lacks mechanical response")
        inputs.append(lookup[row["pool"]][index])
        labels.append(outcomes(r, row["valid"]))
        ids.append((row["seed"], row["source"]))
    x = torch.stack(inputs)
    y = torch.tensor(labels, dtype=x.dtype)
    allowed = [j not in blocked and int(y[:, j-1].sum()) >= 2 for j in range(1, 6)]
    if not any(allowed) or not y[:, -1].any():
        raise ValueError("Missing stable anchors or supported options")
    return x, y, dict(sources=ids, pools=sorted(set(seed for seed, _ in ids)), gate=gate_name,
                      rows=len(ids), positive=int(y[:, :5].any(1).sum()), blocked=sorted(blocked),
                      allowed=allowed, counts=y.sum(0).long().tolist(), features=FEATURE_NAMES,
                      labels_sha=sha(root/gate_name/"training.json"), test="sealed")
