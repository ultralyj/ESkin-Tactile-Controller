"""v3.1.1 B screen. Compare one fixed branch with F at a time, on CPU."""

import json
from pathlib import Path

import numpy as np


BRANCHES = 16
PAUSE = 5
WINDOW = 100
DELAY = 25
TOL_M = 1e-6
COMMAND_TOL = 1e-6
EVENTS = ("wrist", "chassis", "tipped", "dropped", "landed", "regrasp")


def _loss(dual, supported):
    """First frame of five consecutive non-bilateral frames after first support.

    The input starts at the floor, including the prefix, and excludes padding.
    If observation stops during a shorter gap, its first frame is a conservative
    censoring bound. A later policy cannot undo a loss before branching.
    """
    onset = np.flatnonzero(supported)
    if not onset.size:
        return None, None
    start = int(onset[0])
    off = ~dual[start:]
    if len(off) >= 5:
        hits = np.flatnonzero(np.convolve(off, np.ones(5, dtype=int), "valid") == 5)
        if hits.size:
            t = start + int(hits[0])
            return t, t
    return None, start + int(np.flatnonzero(~off)[-1]) + 1


def _commands(audit, delta, start, steps):
    """Same-state comparison with the F shadow in control.AUDIT_NAMES.

    Read only the branch interval. A raw request or open gate is insufficient.
    Chassis interventions must affect protected motion AND final wheel targets.
    For the arms, delta measures the executed normalized joint command, not
    actual tracking or displacement. A closed gate may never change the command.
    """
    if audit.shape != (*delta.shape, 24) or delta.ndim != 2 or delta.shape[1] != len(start):
        raise ValueError("Invalid audit or delta layout")
    t = np.arange(len(delta))[:, None]
    valid = (t >= start) & (t < steps)
    window = valid & (t < start+WINDOW)
    action = np.arange(len(start)) % BRANCHES
    if (not np.isfinite(audit).all(2)[valid].all() or not np.isfinite(delta[valid]).all()
            or (np.abs(audit[..., 15:18]).max(2)[valid] > COMMAND_TOL).any()):
        raise ValueError("Invalid command or protection audit")
    arm_gate = audit[..., 22] > .5
    drive_gate = audit[..., 23] > .5
    arm = audit[..., 14]
    drive = np.abs(audit[..., 6:8] - audit[..., 8:10]).max(2)
    wheel = np.abs(audit[..., 10:12] - audit[..., 12:14]).max(2)
    expected_arm = window & (action >= 6)
    expected_drive = window & (action > 0) & (action <= PAUSE)
    bad = ((arm_gate & ~expected_arm) | (drive_gate & ~expected_drive)
           | ((arm > COMMAND_TOL) & ~arm_gate) | ((drive > COMMAND_TOL) & ~drive_gate)
           | (np.abs(np.maximum(arm, drive)-delta) > COMMAND_TOL))
    if (bad & valid).any():
        raise ValueError("Unexpected control change, gate, or delta mismatch")
    changed = (arm_gate & (arm > COMMAND_TOL)) | (
        drive_gate & (drive > COMMAND_TOL) & (wheel > COMMAND_TOL))
    return (changed & window & (delta > COMMAND_TOL)).sum(0)


def _read(path, count):
    """Release the large impulse array before loading the next repetition."""
    rows = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    n = BRANCHES * count
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as d:
        source, start, steps = (d[k] for k in ("source", "branch_frame", "steps"))
        if (len(rows) != n or any(a.shape != (n,) or a.dtype.kind not in "iu"
                                  for a in (source, start, steps))):
            raise ValueError(f"Invalid B layout: {path}")
        for a in (source, start):
            if not np.all(a.reshape(count, BRANCHES) == a[::BRANCHES, None]):
                raise ValueError(f"Unpaired branch columns: {path}")
        if len(np.unique(source)) != count:
            raise ValueError(f"Repeated source within stage: {path}")
        error = d["error_m"]
        height = d["height_m"]
        if (error.ndim != 2 or error.shape[1] != n or height.shape != error.shape
                or (steps > len(error)).any() or (start < 1).any() or (start >= steps).any()):
            raise ValueError(f"Invalid branch or terminal time: {path}")
        a = d["armor_impulse_Ns"]
        if a.shape[:2] != error.shape or a.ndim != 4 or a.shape[2] < 4 or a.shape[3] != 2:
            raise ValueError(f"Bad load data: {path}")
        arms = a[:, :, :2] + a[:, :, 2:4]
        del a
        valid = np.arange(len(error))[:, None] < steps
        if not (np.isfinite(error[valid]).all() and np.isfinite(height[valid]).all()
                and np.isfinite(arms[valid]).all()):
            raise ValueError(f"Nonfinite replay: {path}")
        dual = (arms[..., 0] > 2e-5).all(2)
        supported = dual & (arms[..., 1] > 0).all(2) & (height > .05)
        del arms
        delta = d["delta"]
        if delta.shape != error.shape:
            raise ValueError(f"Unexpected delta shape: {path}")
        changed = _commands(d["audit"], delta, start, steps)
    for i, row in enumerate(rows):
        if (row["case"] != i or row["task"] != "Air"
                or round(50 * row["seconds"]) != steps[i]
                or (row["clean_carry"] and not row["success"])
                or any(type(row[k]) is not bool for k in (*EVENTS, "success", "clean_carry"))):
            raise ValueError(f"Score/trace mismatch: {path} column {i}")
        end = int(steps[i])
        loss, bound = _loss(dual[:end, i], supported[:end, i])
        if bound is None:
            raise ValueError(f"No supported state: {path} column {i}")
        row.update(source=int(source[i]), start=int(start[i]), end=end, changed=int(changed[i]),
                   loss=loss, loss_bound=bound)
    return rows, error


def _pair(f, alt, error):
    """Progress is the reduction in the original point distance over equal time."""
    start = f["start"]
    stop = min(start + WINDOW, f["end"], alt["end"])
    def gain(row):
        i = row["case"]
        return float(error[start-1, i]) - float(error[stop-1, i])

    progress = gain(alt) - gain(f)
    lost_hit = f["success"] and not alt["success"]
    lost_clean = f["clean_carry"] and not alt["clean_carry"]
    new_clean = alt["clean_carry"] and not f["clean_carry"]
    added = [k for k in EVENTS if alt[k] and not f[k]]
    delay = None if f["loss"] is None else alt["loss_bound"] - f["loss"]
    delayed = delay is not None and delay >= DELAY
    safe = not (added or lost_hit or lost_clean)
    win = alt["changed"] > 0 and safe and progress >= -TOL_M and (delayed or new_clean)
    return dict(source=f["source"], start=start, window=stop-start, f_loss=f["loss"],
                changed_frames=alt["changed"], changed=alt["changed"] > 0,
                loss=alt["loss"], delay_frames=delay, censored=alt["loss"] is None,
                progress_delta_m=progress, added=added, lost_hit=lost_hit, lost_clean=lost_clean,
                gained_hit=alt["success"] and not f["success"], gained_clean=new_clean,
                delayed=delayed, safe=safe, win=win)


def _stage(root, stage, count, names):
    details = {name: [] for name in names[1:]}
    baseline, order = [], None
    for rep in range(2):
        rows, error = _read(root / f"{stage}-{rep}", count)
        base = rows[::BRANCHES]
        keys = [(r["source"], r["start"]) for r in base]
        if order is not None and order != keys:
            raise ValueError(f"Repetitions differ in source or branch age: {stage}")
        order = keys
        baseline.append({k: [r["source"] for r in base if r[k]]
                         for k in ("success", "clean_carry", *EVENTS)})
        for j, name in enumerate(names[1:], 1):
            pairs = [_pair(f, a, error) for f, a in zip(base, rows[j::BRANCHES], strict=True)]
            summary = {k: [p["source"] for p in pairs if p[k]]
                       for k in ("win", "changed", "delayed", "gained_hit", "lost_hit",
                                 "gained_clean", "lost_clean")}
            summary["new_events"] = {k: [p["source"] for p in pairs if k in p["added"]]
                                     for k in EVENTS}
            summary["progress_regressions"] = [p["source"] for p in pairs
                                               if p["progress_delta_m"] < -TOL_M]
            details[name].append(dict(**summary, pairs=pairs))
        del error
    branches = {}
    for j, (name, reps) in enumerate(details.items(), 1):
        def repeated(key):
            return sorted(set(reps[0][key]) & set(reps[1][key]))
        wins = repeated("win")
        raw_clean = repeated("gained_clean")
        clean = sorted(set(raw_clean) & set(wins))
        safe = all(p["safe"] for rep in reps for p in rep["pairs"])
        branches[name] = dict(index=j, family="base" if j < PAUSE else
                              "diagnostic" if j == PAUSE else "arms",
                              improved=len(wins), repeated_wins=wins, repeated_clean=clean,
                              repeated_clean_raw=raw_clean, repeated_changed=repeated("changed"),
                              repeated_delays=repeated("delayed"), safe=safe, reps=reps)
    return dict(count=count, baseline=baseline, branches=branches)


def decide(root, names):
    """Write decision.json and return the same JSON-safe data. No PPO authorization."""
    root = Path(root)
    names = list(names)
    if len(names) != BRANCHES or len(set(names)) != BRANCHES or not all(
            isinstance(x, str) and x for x in names):
        raise ValueError("Expected 16 distinct nonempty action names")
    stages = {stage: _stage(root, stage, n, names)
              for stage, n in (("loaded", 32), ("late", 32), ("stable", 8))}
    candidates = []
    for stage, data in stages.items():
        for name, branch in data["branches"].items():
            stable_safe = stages["stable"]["branches"][name]["safe"]
            reasons = []
            if stage == "stable":
                reasons.append("stable_control_only")
            if branch["index"] == PAUSE:
                reasons.append("pause_control_only")
            if branch["improved"] < 4:
                reasons.append("fewer_than_four_repeated_wins")
            if not branch["safe"]:
                reasons.append("new_event_or_lost_success")
            if not stable_safe:
                reasons.append("stable_regression")
            branch.update(eligible=not reasons, reasons=reasons)
            if not reasons:
                candidates.append(dict(stage=stage, name=name, index=branch["index"],
                                       family=branch["family"], improved=branch["improved"],
                                       repeated_wins=branch["repeated_wins"],
                                       repeated_clean=branch["repeated_clean"]))
    clean = any(c["repeated_clean"] for c in candidates)
    out = dict(version="3.1.1", names=names, stages=stages, candidates=candidates,
               eligible=bool(candidates), local_only=bool(candidates) and not clean,
               repeat_clean_gain=clean,
               criteria=dict(min_repeated=4, loss_frames=5, delay_frames=DELAY,
                             progress="point error reduction vs F, common window",
                             window_frames=WINDOW, progress_tolerance_m=TOL_M,
                             actual_change_required_both=True, command_tolerance=COMMAND_TOL,
                             disallowed_new=list(EVENTS), stable_required=True))
    path = root / "decision.json"
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")
    return out
