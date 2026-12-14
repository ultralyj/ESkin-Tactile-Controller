"""Read-only verification of v2.2.1 planner comparisons and paired case flips."""
import json
from pathlib import Path
import sys

import numpy as np
import torch


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def check(root, key):
    rows = read(root / (key+".json"))
    with np.load(root / (key+".npz")) as data, np.load(root / "T0.npz") as base:
        for name in ("size", "goal", "rotation", "start", "yaw", "task", "initial_qpos",
                     "target_world", "shown_target_world", "scoring_goal", "scoring_points"):
            np.testing.assert_array_equal(data[name], base[name])
        t = np.arange(len(data["error_m"]))[:, None]
        mask = t < data["steps"][None]
        d = np.minimum(data["initial_error_m"], np.where(mask, data["error_m"], np.inf).min(0))
        assert np.isfinite(d).all()
        np.testing.assert_array_equal(d, [r["min_error_m"] for r in rows])
        np.testing.assert_array_equal(d < .02, [r["success"] for r in rows])
        np.testing.assert_array_equal(d < .05, [r["success_5cm"] for r in rows])
        arm = data["armor_impulse_Ns"][:, :, :2] + data["armor_impulse_Ns"][:, :, 2:4]
        lifted = mask & (arm[..., 0] > 2e-5).all(-1) & (arm[..., 1] > 0).all(-1) & (data["height_m"] > .05)
        np.testing.assert_array_equal(lifted.any(0), [r["grasp_lifted"] for r in rows])
        dropped = data["dropped"] & mask
        after = lifted.any(0) & dropped.any(0) & (lifted.argmax(0) < dropped.argmax(0))
        air = data["task"] == "Air"
        with np.load(root / (key+"-effect.npz")) as shadow:
            v = shadow["valid"]
            np.testing.assert_array_equal(mask, v[:len(mask)])
            assert not v[len(mask):].any()
            diff = np.abs(shadow["diff"][v])
            count = [int((x.max(1) > 1e-5).sum()) for x in (diff[:, :12], diff[:, 12:])]
            s = read(root / "summary.json")[key]
            assert count == [s["arm"]["changed_frames"], s["wheel"]["changed_frames"]]
        print(key, "hits,near,cm,grasp,fall,airgrasp,airfall,airclean,arms,wheels,frames",
              int((d < .02).sum()), int((d < .05).sum()), round(float(d.mean()*100), 3),
              lifted.any(0).sum(), after.sum(), lifted.any(0)[air].sum(), after[air].sum(),
              sum(r["clean_carry"] for r in rows), *count, mask.sum())
        return d


def audit(root):
    spec = read(root / "spec.json")
    base = check(root, "T0")
    for seed in spec["seeds"]:
        frozen = check(root, f"{seed}-frozen")
        weights = torch.load(root / f"{seed}-frozen.pt", map_location="cpu", weights_only=True)
        for mode in spec["modes"]:
            key = f"{seed}-{mode}"
            d = frozen if mode == "frozen" else check(root, key)
            log = [json.loads(x) for x in (root / (key+".jsonl")).read_text().splitlines()]
            assert len(log) == spec["updates"]
            for i, row in enumerate(log, 1):
                stats = row["planner"]
                assert row["step"] == i and stats["steps"] == 9*i
                assert stats["max_ratio_error"] < 1e-12
                frac = 0 if mode == "frozen" else spec["planner_ratio"]
                assert abs(stats["planner_lr"]-frac*stats["base_lr"]) < 1e-12
            diff = read(root / (key+"-changes.json"))
            policy = torch.load(root / (key+".pt"), map_location="cpu", weights_only=True)
            for k, record in diff.items():
                name = "planner."+k
                assert (policy[name] != weights[name]).sum().item() == record["changed"]
                assert record["trainable"] or record["changed"] == 0
            print("planner", sum(r["changed"] for r in diff.values()), "/", stats["trainable"],
                  "changed branches", sorted({k.split(".")[0] for k, r in diff.items() if r["changed"]}),
                  "seconds", round(log[-1]["time_s"], 1))
            for label, ref in (("vsT0", base), ("vsFrozen", frozen)):
                print(key, label, "gain", np.flatnonzero((d < .02) & (ref >= .02)).tolist(),
                      "loss", np.flatnonzero((d >= .02) & (ref < .02)).tolist())
    print("Audit passed")


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
