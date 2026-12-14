"""v2.2.4 Air diagnostics. Times relative to first bilateral support; no padding."""
import csv
import json
from pathlib import Path
import sys

import numpy as np


def onset(mask, t, count):
    if len(mask)-t < count:
        return None
    hits = np.flatnonzero(np.convolve(mask[t:].astype(int), np.ones(count), mode="valid") == count)
    return float(hits[0]/50) if len(hits) else None


def cases(root, tag):
    with np.load(root/(tag+".npz")) as d:
        height, arm, speed, z, dropped, tasks, steps = (
            d[k] for k in ("height_m", "armor_impulse_Ns", "speed", "pad_z", "dropped", "task", "steps"))
    both = arm[:, :, :2] + arm[:, :, 2:4]
    contact = (both[..., 0] > 2e-5).all(2)
    support = contact & (both[..., 1] > 0).all(2) & (height > .05)
    for i in np.flatnonzero(tasks == "Air"):
        n = int(steps[i])
        if not support[:n, i].any():
            continue
        t = int(support[:n, i].argmax())
        relative = z[:n, i].mean(1)
        # speed is a pre-decision signal. Align with end-of-step poses.
        yield dict(tag=tag, case=int(i), lift_step=t+1, move_s=onset(speed[1:n, i] > .05, t, 5),
                   slip_s=onset(relative-relative[t] > .02, t, 5),
                   loss_s=onset(~contact[:n, i], t, 5),
                   drop_s=None if dropped[t, i] else onset(dropped[:n, i], t, 1))


def main(root):
    spec = json.loads((root/"spec.json").read_text())
    timeline, stats = [], {}
    with (root/"cases.csv").open(encoding="utf8") as f:
        records = {(r["tag"], int(r["case"])): r for r in csv.DictReader(f)}
    for mode in ("F", "limit"):
        rows = [r for seed in spec["seeds"] for r in cases(root, f"{seed}-{mode}")]
        timeline.extend(rows)
        failed = [r for r in rows if r["drop_s"] is not None]
        moved = [r for r in failed if r["move_s"] is not None and r["move_s"] < r["drop_s"]]
        slipped = [r for r in failed if r["slip_s"] is not None and r["slip_s"] < r["drop_s"]]
        before_loss = [r for r in slipped if r["loss_s"] is None or r["slip_s"]+.08 < r["loss_s"]]
        stats[mode] = dict(dropped=len(failed), after_start=len(moved), over_3s=sum(r["drop_s"]>3 for r in failed),
                           median_drop_s=float(np.median([r["drop_s"] for r in failed])),
                           slip_before_drop=len(slipped), slip_confirmed_before_loss=len(before_loss),
                           move_before_slip=sum(r in moved and r["move_s"] < r["slip_s"] for r in before_loss))
    times = {(r["tag"], r["case"]): r["drop_s"] for r in timeline if r["drop_s"] is not None}
    delay = np.array([times[(tag.replace("-F", "-limit"), i)]-time for (tag, i), time in times.items()
                      if tag.endswith("-F") and (tag.replace("-F", "-limit"), i) in times])
    stats["common_drops"] = dict(n=len(delay), later=int((delay > 0).sum()), earlier=int((delay < 0).sum()),
                                 unchanged=int((delay == 0).sum()),
                                 median_delay_s=float(np.median(delay)) if len(delay) else None)
    rng = np.random.default_rng(224)
    for name in ("down3_cm", "integrated_cm"):
        grouped = {}
        for (tag, i), r in records.items():
            other = records[(tag.replace("-F", "-limit"), i)]
            if tag.endswith("-F") and r["task"] == "Air" and r["grasp"] == other["grasp"] == "1":
                grouped.setdefault(i, []).append(float(other[name])-float(r[name]))
        delta = np.array([np.mean(grouped[i]) for i in sorted(grouped)])
        boot = np.median(delta[rng.integers(0, len(delta), (10000, len(delta)))], 1)
        stats[name] = dict(cases=len(delta), improved=int((delta < 0).sum()),
                           median_change=float(np.median(delta)), interval95=np.percentile(boot, [2.5, 97.5]).tolist())
    with (root/"timeline.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(timeline[0]))
        writer.writeheader()
        writer.writerows(timeline)
    print(stats)
    (root/"timeline.json").write_text(json.dumps(stats, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
