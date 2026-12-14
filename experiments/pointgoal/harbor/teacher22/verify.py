"""Read-only v2.2 paired pilot audit, including the time order of lift and drop."""
import json
from pathlib import Path
import sys

import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def audit(root):
    spec = read(root / "spec.json")
    summary = read(root / "summary.json")
    static = {}
    previous = None
    for tag in ["T0", *spec["groups"]]:
        rows = read(root / (tag + ".json"))
        assert len(rows) == spec["cases"]
        with np.load(root / (tag + ".npz")) as data:
            for k in ("initial_qpos", "size", "start", "yaw", "goal", "rotation",
                      "target_world", "scoring_points", "scoring_goal", "task"):
                np.testing.assert_array_equal(static.setdefault(k, data[k]), data[k])
            np.testing.assert_array_equal(data["target_world"], data["shown_target_world"])
            steps, err, height = data["steps"], data["error_m"], data["height_m"]
            drops, impulse = data["dropped"], data["armor_impulse_Ns"]
            arms = impulse[:, :, :2] + impulse[:, :, 2:4]
            lift = (height > .05) & (arms[..., 0] > 2e-5).all(-1) & (arms[..., 1] > 0).all(-1)
            after = []
            for i, row in enumerate(rows):
                end = int(steps[i])
                assert 0 < end <= 1000 and row["case"] == i and row["task"] == data["task"][i]
                d = np.r_[data["initial_error_m"][i], err[:end, i]]
                assert np.isfinite(d).all() and np.isclose(d.min(), row["min_error_m"])
                hit = np.flatnonzero(d < .02)
                assert bool(hit.size) == row["success"]
                assert (hit[0]/50 if hit.size else None) == row["first_s"]
                assert end == 1000 or hit.size or row["tipped"]
                up = np.flatnonzero(lift[:end, i])
                assert bool(up.size) == row["grasp_lifted"]
                fall = np.flatnonzero(drops[:end, i])
                assert bool(fall.size) == row["dropped"]
                if up.size and fall.size and fall[0] > up[0]:
                    after.append((i, (fall[0]-up[0])/50))
            a = np.asarray([r["success"] for r in rows])
            assert summary[tag]["all"]["hits"] == int(a.sum())
            print(tag, "hits", int(a.sum()), "drop after grasp", len(after),
                  "Air", sum(i % 3 == 1 for i, _ in after),
                  "median interval s", np.median([t for _, t in after]) if after else None)
            if previous is not None:
                print("paired gains/losses", int((a & ~previous).sum()), int((~a & previous).sum()))
                log = [json.loads(s) for s in (root / (tag + ".jsonl")).read_text().splitlines()]
                assert [s["step"] for s in log] == list(range(1, spec["updates"]+1))
                print("train s, steps/s, ended, hits, shaping", round(log[-1]["time_s"], 2),
                      round(spec["n"]*spec["horizon"]*len(log)/log[-1]["time_s"]),
                      sum(s["episodes"] for s in log), sum(s["reached"] for s in log),
                      log[-1]["shaping"])
            previous = a
    print("Paired evaluation audit passed.")


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
