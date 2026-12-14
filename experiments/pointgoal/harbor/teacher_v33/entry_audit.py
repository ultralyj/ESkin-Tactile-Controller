"""3.3.6-P5. Recompute approach geometry from logged poses only, never fed to a policy."""
from pathlib import Path
import json
import sys

import numpy as np

from .night_ledger import digest, read

VERSION = "3.3.6-P5"
TICKS = 5
RANGE = (.525, .665)
CENTER_RAD = .050
FACE_RAD = .080


def pose_errors(q, box):
    """Robot forward is -Y. Box yaw is from the first column of the world rotation."""
    if q.ndim != 3 or q.shape[-1] < 7 or box.shape != (*q.shape[:2], 12):
        raise ValueError("Missing base or box pose")
    w, x, y, z = q[:, :, 3:7].transpose(2, 0, 1)
    heading = np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))
    dx, dy = (box[:, :, :2]-q[:, :, :2]).transpose(2, 0, 1)
    c, s = np.cos(heading), np.sin(heading)
    bearing = np.arctan2(c*dx+s*dy, s*dx-c*dy)
    yaw_diff = np.arctan2(box[:, :, 6], box[:, :, 3])-heading
    face = np.abs((yaw_diff + np.pi/4) % (np.pi/2) - np.pi/4)
    return np.hypot(dx, dy), np.abs(bearing), face


def first_window(mask):
    if mask.ndim != 2 or mask.dtype != np.bool_ or len(mask) < TICKS:
        raise ValueError("Invalid measurement window")
    # Index of the final tick, using zero-based time indices like the raw observations.
    hit = mask.copy()
    for dt in range(1, TICKS):
        hit[dt:] &= mask[:-dt]
    hit[:TICKS-1] = False
    return np.where(hit.any(0), hit.argmax(0), -1)


def events(trace):
    arm = trace["armor_impulse_Ns"]
    live = np.arange(len(arm))[:, None] < trace["steps"][None, :]
    dual = ((arm[:, :, :2, 0]+arm[:, :, 2:4, 0]) > 2e-5).all(2)
    hazards = ((trace["wrist_end_N"] > 0) | trace["chassis_hit_50hz"].astype(bool)
               | trace["dropped"].astype(bool) | trace["tipped"].astype(bool))
    ok = live & ~np.maximum.accumulate(hazards, axis=0)
    return ok, dual


def evaluate(trace):
    ok, dual = events(trace)
    q, obj = trace["qpos"], trace["box_pose_50hz"]
    r, angle, face = pose_errors(q, obj)
    if (len(q) < TICKS or q.shape[:2] != ok.shape or not np.isfinite(q[ok]).all()
            or not np.isfinite(obj[ok]).all() or np.any(trace["steps"] > len(q))
            or np.any(trace["steps"] <= 0)
            or not np.allclose((q[:, :, 3:7][ok]**2).sum(1), 1., atol=.001)):
        raise ValueError("Invalid history")
    before = ok & ~np.maximum.accumulate(dual, axis=0)
    radial = before & (r > RANGE[0]) & (r < RANGE[1])
    centered = radial & (angle < CENTER_RAD)
    face_ok = centered & (face < FACE_RAD)
    outcomes = dict(near=first_window(radial), centered=first_window(centered),
                    aligned=first_window(face_ok))
    accepted = dual & ok
    outcomes["dual"] = np.where(accepted.any(0), accepted.argmax(0), -1)
    aligned = outcomes["aligned"] >= 0
    outcomes["then_dual"] = np.where(aligned, outcomes["dual"], -1)
    return outcomes


def report(file):
    with np.load(file) as z:
        data = evaluate(z)
        n = len(z["steps"])
        groups = {"all": np.ones(n, dtype=bool)}
        if "task" in z.files:
            groups.update({str(t):z["task"] == t for t in np.unique(z["task"])})
    summary = {group: {"n": int(which.sum()), **{k: int((x[which] >= 0).sum())
               for k, x in data.items()}} for group, which in groups.items()}
    return dict(sha=digest(file), counts=summary, tick={k:v.tolist() for k,v in data.items()})


def audit(root, job):
    if job not in {"bc02", "bc03", "bc04", "bc05", "bc06", "bc07", "ground01", "ground02",
                   "more01", "more02", "more03", "more04"}:
        raise ValueError("Only development or training diagnostics")
    folder = root/job
    end = read(root/(job+"-end.json"))
    if end["test"] != "sealed" or end["stage"] != "finished" and job != "more04":
        raise ValueError("Cannot analyse a live or incomplete run")
    if job.startswith("ground"):
        files = [folder/"dev"/"F.npz"]
    elif job.startswith("more"):
        files = [folder/"ground.npz"]
    else:
        files = sorted(folder.glob("*.npz"))
    if not files:
        raise ValueError("No recorded trace")
    out = {}
    for file in files:
        result = report(file)
        out[file.stem] = result
        if job.startswith("bc"):
            raw = read(file.with_suffix(".json"))
            if len(raw) != result["counts"]["all"]["n"] or any(v["case"] != i for i, v in enumerate(raw)):
                raise ValueError("Wrong number or order of cases")
            if (folder/"contact.json").is_file():
                item = read(folder/"contact.json")[file.stem]
                expected = np.flatnonzero(np.array(result["tick"]["dual"]) >= 0).tolist()
                if item.get("before_event", expected) != expected:
                    raise ValueError("Unexpected first contact")
        print(file.stem, result["counts"]["all"])
    path = root/"entry-audits"
    path.mkdir(exist_ok=True)
    obj = dict(version=VERSION, role="descriptive_replay_only", job=job, samples=TICKS,
               range_m=RANGE, center_rad=CENTER_RAD, face_rad=FACE_RAD, hz=50, test="sealed",
               exclude="at or after any event; alignment must precede first dual contact",
               method=digest(Path(__file__)), reports=out)
    with (path/(job+".json")).open("x", encoding="utf8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    root, *jobs = sys.argv[1:]
    for job in jobs:
        audit(Path(root), job)
