"""3.3.2. Training-only failure localization for the latched carrier.
Read-only with respect to replay archives. The stage labels are diagnostics.
"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from .evidence import read, save, HAZARDS


def describe(trace, row, col):
    steps = int(trace["steps"][col])
    start = row["age"]
    arm = trace["audit"][start:steps, col, 22] > .5
    actual = trace["delta"][start:steps, col] > 1e-5
    since = np.flatnonzero(arm & actual)
    take = int(since[0]+start) if len(since) else None
    loss = row["loss"]
    if row["clean_carry"]:
        reason = "clean"
    elif row["success"]:
        reason = "hit_not_clean"
    elif take is None:
        reason = "no_intervention"
    elif row["dropped"]:
        reason = "drop_after" if loss is None or loss >= take else "drop_before"
    else:
        reason = "miss_still_held" if loss is None else "miss_lost_contact"
    best = round(row["best_s"]*50)
    pose = trace["initial_pose"][col] if not best else trace["box_pose_50hz"][best-1, col]
    offset = pose[:3] - trace["goal"][col]
    entry = dict(source=row["source"], mode=col%6, start=start, steps=steps, activated=take,
                 lost=loss, reason=reason, clean=row["clean_carry"], dropped=row["dropped"],
                 any_event=any(row[k] for k in HAZARDS), near=row["success_5cm"],
                 contact_recovered=row["regrasp"], best_frame=best, error_m=row["min_error_m"],
                 best_xy_m=float(np.linalg.norm(offset[:2])), best_z_m=float(offset[2]),
                 angle_deg=row["angle_deg"], lost_after_s=None if take is None or loss is None else
                 .02*(loss-take))
    if (not np.isclose(np.linalg.norm(offset), row["center_m"], atol=1e-5)
            or row["source"] != int(trace["source"][col])):
        raise ValueError("Invalid best pose or source")
    return entry


def summary(rows):
    if not rows:
        return {}
    def median(key, absolute=False):
        a = [r[key] for r in rows if r[key] is not None]
        if not a:
            return None
        return float(np.median(np.abs(a) if absolute else a))
    return dict(n=len(rows), clean=sum(r["clean"] for r in rows), drop=sum(r["dropped"] for r in rows),
                any_event=sum(r["any_event"] for r in rows), near=sum(r["near"] for r in rows),
                best_error_m=median("error_m"), xy_m=median("best_xy_m"),
                abs_z_m=median("best_z_m", True), z_m=median("best_z_m"),
                angle_deg=median("angle_deg"), lost_after_s=median("lost_after_s"))


def report(root, names, output):
    details = [[], []]
    for job in names:
        folder = root/job
        design = read(folder/"design.json")
        if design["version"] != "3.3.2" or design["pool"].startswith("motion"):
            raise ValueError("Diagnostic must use training pools only")
        for start in range(0, len(design["indices"]), 85):
            for rep in range(2):
                stem = folder/f"batch-{start}-{rep}"
                rows = read(stem.with_suffix(".json"))
                with np.load(stem.with_suffix(".npz")) as z:
                    trace = {k:z[k] for k in ("initial_pose", "box_pose_50hz", "goal", "steps",
                                               "audit", "delta", "source")}
                details[rep].extend(dict(pool=design["pool"], **describe(trace, r, i))
                                    for i, r in enumerate(rows))
    out = []
    for data in details:
        keys = Counter((r["pool"], r["source"]) for r in data)
        if not all(n == 6 for n in keys.values()):
            raise ValueError("Missing or duplicated mode")
        result = {}
        for mode in range(6):
            group = [r for r in data if r["mode"] == mode]
            reasons = sorted(set(r["reason"] for r in group))
            result[mode] = dict(all=summary(group), groups={
                reason:summary([r for r in group if r["reason"] == reason]) for reason in reasons})
        out.append(result)
    dest = root/output
    dest.mkdir()
    save(dest/"summary.json", dict(version="3.3.2", jobs=names, repeats=out))
    for j, data in enumerate(details):
        save(dest/f"cases-{j}.json", data)


if __name__ == "__main__":
    root, jobs, output = sys.argv[1:]
    report(Path(root), jobs.split(","), output)
