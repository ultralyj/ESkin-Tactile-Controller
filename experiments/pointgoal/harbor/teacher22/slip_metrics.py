"""v2.2.4 replay-only assessment. Reconstruct support and never count padding."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from .verify_authority import check_replay, read, PAIRED


def describe_case(row, first, end, height, pads, force, slip, changed, carry):
    if first < 0:
        return {}
    # Include the actual lift frame and up to 150 subsequent 20 ms intervals.
    stop = min(end, first+151)
    z = pads[first:stop].mean(1)
    down = float(np.maximum(0., z-z[0]).max())
    above = height[first:stop] > .025
    slip_v = slip[first+1:stop].mean(1)
    normal = force[first:stop]
    # The speed proxy goes to zero at contact loss. Report the separate
    # geometric displacement, loss of height and full-episode drop as well.
    held = bool(above.all() and (stop-first == 151 or row["clean_carry"]))
    began = np.flatnonzero(carry[first:end])
    return dict(first=first+1, held3=int(held), down3_cm=100*down,
                secure3=int(held and down < .05), load_frames=int(above.sum()),
                integrated_cm=float(np.maximum(0., -slip_v).sum()*2),
                peak_n=float(normal.max()), p95_n=float(np.percentile(normal, 95)),
                carry_step=first+int(began[0])+1 if len(began) else None,
                changed=int(np.count_nonzero(changed[first:end] > 1e-6)))


def analyze(root, tag, spec, summary, ref):
    rows = read(root/(tag+".json"))
    with np.load(root/(tag+".npz")) as d:
        for field in PAIRED:
            np.testing.assert_array_equal(d[field], ref[field], err_msg=field)
        if spec["dev"] == 221217:
            _, falls, steps = check_replay(d, rows, summary)
        else:
            steps = d["steps"]
        valid = np.arange(spec["steps"])[:, None] < steps
        loads = d["armor_impulse_Ns"]
        arms = loads[:, :, :2]+loads[:, :, 2:4]
        support = valid & (arms[..., 0] > 2e-5).all(2) & (arms[..., 1] > 0).all(2) & (d["height_m"] > .05)
        first = np.where(support.any(0), support.argmax(0), -1)
        prior = np.zeros_like(support)
        prior[1:] = support[:-1]
        np.testing.assert_array_equal(prior[valid], d["prior_load"][valid])
        delta = d["delta"]
        gate = d["grip"][:, :, 0].astype(bool)
        np.testing.assert_array_equal(delta[valid & ~gate], 0)
        np.testing.assert_array_equal((np.maximum.accumulate(prior, axis=0) | ~gate)[valid], True)
        assert np.max(np.abs(d["grip"][:, :, 1][valid])) <= .026001
        if tag.split("-")[1] in ("F", "repeat"):
            np.testing.assert_array_equal(delta[valid], 0)
        if spec["fork"]:
            np.testing.assert_array_equal(d["fork_at"], np.where((first >= 0) & (first+1 < steps), first+1, -1))
            prefix = valid & ~np.maximum.accumulate(prior, axis=0)
            for key in ("qpos", "applied_action_50hz", "armor_impulse_Ns", "error_m"):
                np.testing.assert_array_equal(d[key][prefix], ref[key][prefix])
        pads, height, slip, carry = (d[key] for key in ("pad_z", "height_m", "slip", "carry"))
        drops = d["dropped"]
        result = []
        for i, row in enumerate(rows):
            t, end = int(first[i]), int(steps[i])
            down = np.flatnonzero(drops[:end, i])
            fall = int(t >= 0 and len(down) and t < down[0])
            if spec["dev"] == 221217:
                assert fall == int(falls[i])
            stats = describe_case(row, t, end, height[:, i], pads[:, i], arms[:, i, :, 0]/.02,
                                  slip[:, i], delta[:, i], carry[:, i])
            result.append(dict(tag=tag, case=i, task=row["task"], hit=int(row["success"]),
                               clean=int(row["clean_carry"]), grasp=int(t >= 0), drop=fall,
                               landed=int(row["landed"]), wrist=int(row["wrist"]), chassis=int(row["chassis"]),
                               regrasp=int(row["regrasp"]), best_cm=row["min_error_m"]*100, **stats))
        return result


def aggregate(rows):
    counts = {k: sum(r.get(k, 0) for r in rows) for k in
              ("hit", "clean", "grasp", "drop", "held3", "secure3", "landed", "wrist", "chassis", "regrasp")}
    counts["n"] = len(rows)
    for key in ("down3_cm", "integrated_cm", "peak_n", "p95_n"):
        values = [r[key] for r in rows if key in r]
        counts[key] = float(np.median(values)) if values else None
    counts["max_n"] = max((r["peak_n"] for r in rows if "peak_n" in r), default=None)
    counts["best_cm"] = float(np.mean([r["best_cm"] for r in rows]))
    return counts


def main(root):
    if not __debug__:
        raise RuntimeError("Run without -O")
    spec = read(root/"spec.json")
    old = root.parent/"teacher22-loaded01"
    groups = {}
    for seed in spec["seeds"]:
        assert hashlib.sha256((old/f"{seed}-F.pt").read_bytes()).hexdigest() == spec["weights"][str(seed)]
        report = read(root/f"{seed}-summary.json")
        with np.load(root/f"{seed}-F.npz") as f:
            ref = {k: f[k] for k in (*PAIRED, "qpos", "applied_action_50hz", "armor_impulse_Ns", "error_m")}
        if spec["dev"] == 221217:
            with np.load(old/f"{seed}-F.npz") as original:
                for field in PAIRED:
                    np.testing.assert_array_equal(ref[field], original[field], err_msg=field)
        for mode in spec["modes"]:
            tag = f"{seed}-{mode}"
            groups[tag] = analyze(root, tag, spec, report["results"][mode], ref)
    records = sum(groups.values(), [])
    with (root/"cases.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in records for k in row)))
        writer.writeheader()
        writer.writerows(records)
    for mode in spec["modes"]:
        groups[mode] = sum([groups[f"{seed}-{mode}"] for seed in spec["seeds"]], [])
    result = {tag: {task: aggregate([r for r in rows if task == "all" or r["task"] == task])
                    for task in ("all", "Air", "Lift", "Ground")} for tag, rows in groups.items()}
    for mode in spec["modes"]:
        print(mode, result[mode]["Air"], "all hits", result[mode]["all"]["hit"])
    (root/"audit.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
