"""3.3.2-R2. Join one causal turn observation to an already verified action-2 label."""
from pathlib import Path

import torch
from harbor.pointgoal.core import sha
from .evidence import read, MIN_TRAIN
from .hold_data import training_tensors
from .learn import load
from .turn import NAMES
from .capacity import NCONSTRAINT


def aligned(root, gate, turns):
    _, targets, info = training_tensors(root, gate)
    if not info["allowed"][1] or not {3, 4, 5} <= set(info["blocked"]):
        raise ValueError("Only the approved pivot hold may be learned")
    feature_map = {}
    evidence = []
    for name in turns:
        folder = root/name
        spec = read(folder/"spec-turn.json")
        report = read(folder/"summary.json")
        if (spec.get("njmax") != NCONSTRAINT or
                read(root/(name+"-end.json")).get("result") != "timing_verified" or
                spec["seed"] not in info["pools"] or spec["seed"] != report["seed"] or
                spec["hold_sha"] != sha(Path(__file__).with_name("hold.py")) or
                spec["window_sha"] != sha(Path(__file__).with_name("turn.py")) or
                tuple(spec["names"]) != NAMES or report["new_tips"] or report["gains"] < MIN_TRAIN
                or report["tensor_sha"] != sha(folder/"trigger.pt")):
            raise ValueError("Missing timing verification or changed observation")
        evidence.append(report["tensor_sha"])
        turn = load(folder/"trigger.pt")
        rows = read(folder/"records.json")
        if not (len(rows) == len(turn["indices"]) == len(turn["x"]) == len(turn["at"]) == report["n"]
                and turn["indices"] == spec["indices"]):
            raise ValueError("Incomplete turn pool")
        for j, r in enumerate(rows):
            key = (r["seed"], r["source"])
            if (key in feature_map or r["index"] != turn["indices"][j] or
                    r["trigger"][0] != int(turn["at"][j]) or r["seed"] != spec["seed"]):
                raise ValueError("Invalid turn identity")
            feature_map[key] = turn["x"][j] if r["trigger"][0] >= r["age"] else None
    if set(feature_map) != set(info["sources"]):
        raise ValueError("Training scene coverage mismatch")
    keep = [i for i, key in enumerate(info["sources"]) if feature_map[key] is not None]
    x = torch.stack([feature_map[info["sources"][i]] for i in keep])
    y = targets[keep].clone()
    y[:, [0, 2, 3, 4, 5, 7, 8, 9]] = 0
    positive = int(y[:, 1].sum())
    if (positive < MIN_TRAIN or int(y[:, -1].sum()) == 0 or x.shape[1] != len(NAMES)
            or not torch.isfinite(x).all()):
        raise ValueError("Insufficient turn supervision")
    valid = [info["sources"][i] for i in keep]
    info.update(before_filter=len(info["sources"]), sources=valid, rows=len(x), positive=positive,
                mask_note="Only 0 and 2 may be executed", counts=y.sum(0).long().tolist(),
                allowed=[False, True, False, False, False], features=NAMES, trigger_files=turns,
                trigger_hashes=evidence, non_triggered=len(feature_map)-len(x))
    return x, y, info
