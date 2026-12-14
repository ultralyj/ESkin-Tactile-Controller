"""3.3.2. Audit and bundle ground demonstrations for a sensor-only point policy.

The examples are the original commands after the teacher's guard. The metadata
is separate and never passed to the student. Use complete scenes for splits.
No evaluation or policy-selection pool may be used here.
"""
from pathlib import Path
import sys

import numpy as np
import torch

from harbor.pointgoal.core import sha
from harbor.pointgoal.environment import limit_student_action
from .evidence import read, save
from .hold_data import permissions
from .learn import load, save as save_weights
from .point_demos import DEMO_SEEDS, INPUTS, STRIDE, VERSION, WIDTHS, unpack


def audit_scene(row, data, executed, delta, steps, stride=STRIDE):
    """Compare each label and the preceding 50 Hz action to the full replay."""
    j, n = row["source"], row["steps"]
    if n != int(steps[j]) or n < 1 or n > len(executed):
        raise ValueError("Missing or incorrect terminal")
    frames = np.arange(0, n, stride)
    if len(frames) != row["count"] or len(data) != len(frames):
        raise ValueError("Truncated scene")
    prev = np.zeros_like(executed[frames, j])
    prev[1:] = executed[frames[1:]-1, j]
    obs, labels = unpack(data)
    if not (np.array_equal(labels.numpy(), executed[frames, j].astype(np.float16))
            and np.array_equal(obs["proprio"][:, -14:].numpy(), prev.astype(np.float16))):
        raise ValueError("Bad time alignment for preceding command or executed label")
    changed = delta[frames, j] > 1e-5
    full = np.flatnonzero(delta[:n, j] > 1e-5)
    if (int(changed.sum()) != row["changed_samples"] or bool(len(full)) != bool(row["mode"])
            or (len(full) and (int(full[0]) != row["servo_start"]
                             or not 0 <= row["first_support"] <= int(full[0])))):
        raise ValueError("Inconsistent arm intervention")
    return torch.from_numpy(changed)


def audit_file(root, name):
    folder = root/name
    doc = read(folder/"index.json")
    plan = read(folder/"frozen.json")
    path = folder/"point_student.pt"
    if (name not in DEMO_SEEDS or doc["version"] != VERSION or doc["test"] != "sealed"
            or doc["seed"] != plan["seed"] or doc["surface_seed"] != DEMO_SEEDS[name]
            or doc["surface_seed"] != plan["stream"] or doc["pool"] != plan["training_pool"]
            or doc["sha"] != sha(path) or doc["stride"] != STRIDE or doc["execution_hz"] != 50
            or doc["columns"] != list(WIDTHS)
            or doc["inputs"] != {k:list(v) for k,v in INPUTS.items()}
            or read(root/(name+"-end.json"))["result"] != "student_format_verified"):
        raise ValueError("Incorrect demonstration identity or layout")
    permitted, blocked = permissions(root, plan["gate"])
    allow = {r["source"]: r["action"] for r in permitted
             if (r["pool"], r["seed"]) == (doc["pool"], doc["seed"])}
    if not allow or not {3, 4, 5} <= blocked:
        raise ValueError("Unverified training data")
    data = load(path)
    scores = read(folder/"ground.json")
    flags, seen, offset = [], set(), 0
    with np.load(folder/"ground.npz") as z:
        executed, delta, steps = z["applied_action_50hz"], z["delta"], z["steps"]
    for r in doc["index"]:
        j = r["source"]
        if (j in seen or r["offset"] != offset or j not in plan["selected"]
                or scores[j]["source"] != j or not scores[j]["clean_carry"]
                or not scores[j]["success"] or r["mode"] != plan["actions"][j]
                or r["mode"] != allow.get(j, 0) or r["mode"] in blocked):
            raise ValueError("Duplicate, failing, or unauthorized scene")
        seen.add(j)
        block = data[offset:offset+r["count"]]
        flags.append(audit_scene(r, block, executed, delta, steps))
        offset += len(block)
    if (len(seen) != doc["scenes"] or offset != len(data) or len(data) != doc["rows"]
            or sum(r["mode"] != 0 for r in doc["index"]) != doc["controlled_scenes"]):
        raise ValueError("Inconsistent demonstration counts")
    return data, torch.cat(flags), doc


@torch.no_grad()
def stats(data, flags):
    obs, y = unpack(data)
    skin = obs["skin"][:, :42].reshape(-1, 2, 21).amax(2) > 0
    previous = obs["proprio"][:, -14:].float()
    command = y.float()
    projection = limit_student_action(command, obs["cloud"].float())
    diff = (projection-command).abs()
    if diff[:, :12].any():
        raise ValueError("Student limiter unexpectedly changed arm commands")
    def summary(sel):
        if not sel.any():
            return dict(rows=0)
        x = diff[sel, -2:]
        touches = skin[sel]
        step = (command[sel]-previous[sel]).abs()
        return dict(rows=int(sel.sum()), touch_by_arm=touches.sum(0).tolist(),
                    touch_both=int(touches.all(1).sum()), touch_any=int(touches.any(1).sum()),
                    student_limit_gt_001=int((x.amax(1) > .001).sum()),
                    student_limit_gt_10pct=int((x.amax(1) > .1).sum()),
                    max_limit_per_axis=x.amax(0).tolist(), previous_arm_mae=float(step[:, :12].mean()),
                    previous_drive_mae=step[:, 12:].mean(0).tolist())
    return dict(all=summary(torch.ones_like(flags)), servo_changed=summary(flags))


def bundle(root, job, names):
    if not names or len(names) != len(set(names)) or not set(names) <= set(DEMO_SEEDS):
        raise ValueError("Expected distinct recorded training sources")
    dest = root/job
    if dest.exists() or dest.parent != root:
        raise ValueError("Choose a new bundle folder")
    data, changed, sources, rows = [], [], {}, []
    offset = 0
    for name in names:
        examples, mask, doc = audit_file(root, name)
        if doc["seed"] in {q["seed"] for q in sources.values()}:
            raise ValueError("Duplicate pool")
        sources[name] = dict(seed=doc["seed"], pool=doc["pool"], sha=doc["sha"],
                             scenes=doc["scenes"], offset=offset, **stats(examples, mask))
        for row in doc["index"]:
            rows.append({**row, "seed":doc["seed"], "offset":offset+row["offset"]})
        offset += len(examples)
        data.append(examples)
        changed.append(mask)
    data, changed = torch.cat(data), torch.cat(changed)
    summary = stats(data, changed)
    dest.mkdir()
    examples_path, mask_path = dest/"examples.pt", dest/"servo_changed.pt"
    save_weights(examples_path, data)
    save_weights(mask_path, changed)
    if not (torch.equal(load(examples_path), data) and torch.equal(load(mask_path), changed)):
        raise ValueError("Bundle round-trip mismatch")
    counts = [sum(r["mode"] == i for r in rows) for i in range(3)]
    report = dict(version=VERSION, test="sealed", student_updates=0, sources=sources,
                  scenes=len(rows), per_mode=counts, inputs=INPUTS, columns=WIDTHS, stride=STRIDE,
                  execution_hz=50, role="training_only", examples_sha=sha(examples_path),
                  marker_sha=sha(mask_path), code_sha=sha(Path(__file__)),
                  checked_prior_and_label=True, **summary)
    save(dest/"scenes.json", rows)
    save(dest/"summary.json", report)
    print(len(rows), counts, summary, flush=True)
    return report


if __name__ == "__main__":
    root, job, *names = sys.argv[1:]
    torch.set_num_threads(2)
    bundle(Path(root), job, names)
