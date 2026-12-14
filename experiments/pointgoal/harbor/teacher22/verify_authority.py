"""Read-only CPU audit of the v2.2.2 paired chassis authority experiment."""
import json
from pathlib import Path
import sys

import numpy as np
import torch


TASKS = ("Lift", "Air", "Ground")
BRANCHES = ("approach", "drive", "pivot")
PAIRED = ("size", "goal", "rotation", "start", "yaw", "task", "initial_qpos",
          "initial_error_m", "initial_pose", "target_world", "shown_target_world",
          "shown_case", "scoring_points", "scoring_goal", "load_groups")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def weights(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def check_replay(data, rows, summary):
    """Recompute episode scores and timing from unpadded frames, including t=0."""
    tasks, steps, error = data["task"], data["steps"], data["error_m"]
    n = len(rows)
    assert data["kind"] == "box" and data["split"] == "dev" and data["seed"] == 221217
    np.testing.assert_array_equal(tasks, np.tile(TASKS, n // 3))
    np.testing.assert_array_equal(data["shown_case"], np.arange(n))
    np.testing.assert_array_equal(data["shown_target_world"], data["target_world"])
    assert error.shape == (steps.max(), n) and 1 <= steps.min() <= steps.max() <= 1000
    valid = np.arange(len(error))[:, None] < steps
    distances = np.vstack((data["initial_error_m"], np.where(valid, error, np.inf)))
    assert np.isfinite(error[valid]).all() and np.isfinite(distances[0]).all()
    best, hit = distances.min(0), distances < .02
    success = hit.any(0)
    np.testing.assert_array_equal(data["success"], success)
    np.testing.assert_array_equal(data["min_error_m"], best)
    np.testing.assert_array_equal(data["successes"], np.flatnonzero(success))
    np.testing.assert_array_equal(data["failures"], np.flatnonzero(~success))
    first_hit = hit.argmax(0)
    first_stop = np.where(success, np.maximum(1, first_hit), 1000)
    tipped = valid & data["tipped"]
    first_stop = np.minimum(first_stop, np.where(tipped.any(0), tipped.argmax(0)+1, 1000))
    np.testing.assert_array_equal(steps, first_stop)

    loads = data["armor_impulse_Ns"]
    assert tuple(data["load_groups"][:4]) == ("left_forearm", "right_forearm", "left_upper", "right_upper")
    arms = loads[:, :, :2] + loads[:, :, 2:4]
    dual = (arms[..., 0] > 2e-5).all(-1) & valid
    air = (data["height_m"] > .05) & valid
    support = dual & air & (arms[..., 1] > 0).all(-1)
    ground = (loads[:, :, data["load_groups"].tolist().index("ground"), 0] > 0) & valid
    landed = (ground[1:] & np.maximum.accumulate(air, axis=0)[:-1]).any(0)
    drop = data["dropped"] & valid
    assert not (drop[:-1] & ~drop[1:] & valid[1:]).any(), "Drop flags must latch"
    # pilot.summarize counts co-occurrence. Report temporal order separately.
    after = support.any(0) & drop.any(0) & (support.argmax(0) < drop.argmax(0))
    chassis = (data["chassis_hit_50hz"] & valid).any(0)
    wrist = ((data["wrist_end_N"] > 0) & valid).any(0)
    xy = data["box_pose_50hz"][..., :2]
    direction = data["goal"][:, :2] - data["start"][:, :2]
    clean = np.zeros(n, dtype=bool)
    for i, row in enumerate(rows):
        regrasp = bool((np.diff(np.flatnonzero(dual[:, i])) > 5).any())
        progress = 0.
        if tasks[i] == "Air" and support[:, i].any():
            vec = direction[i]
            offset = xy[steps[i]-1, i] - xy[support[:, i].argmax(), i]
            progress = float((offset @ vec) / float(vec @ vec))
        clean[i] = (success[i] and progress >= .5 and not
                    (regrasp or landed[i] or chassis[i] or wrist[i] or drop[:, i].any() or tipped[:, i].any()))
        expected = dict(case=i, task=tasks[i], success=success[i], success_5cm=best[i] < .05,
                        min_error_m=best[i], first_s=first_hit[i]/50 if success[i] else None,
                        best_s=distances[:, i].argmin()/50, seconds=steps[i]/50,
                        initial_error_m=distances[0, i], final_error_m=error[steps[i]-1, i],
                        lifted=air[:, i].any(), grasp_lifted=support[:, i].any(), regrasp=regrasp,
                        landed=landed[i], dropped=drop[:, i].any(), tipped=tipped[:, i].any(),
                        chassis=chassis[i], wrist=wrist[i], clean_carry=clean[i])
        for field, value in expected.items():
            assert row[field] == value, (i, field, row[field], value)
        assert abs(progress-row["airborne_progress_fraction"]) < 1e-6, i

    for task in ("all", *TASKS):
        mask = np.ones(n, dtype=bool) if task == "all" else tasks == task
        expected = dict(n=mask.sum(), hits=success[mask].sum(), near=(best[mask] < .05).sum(),
                        grasp=support.any(0)[mask].sum(), drop=(support.any(0) & drop.any(0))[mask].sum(),
                        any_drop=drop.any(0)[mask].sum(), clean=clean[mask].sum(),
                        wrist=wrist[mask].sum(), chassis=chassis[mask].sum())
        for field, value in expected.items():
            assert summary[task][field] == value, (task, field, value)
        assert abs(summary[task]["mean_best_cm"] - best[mask].astype(float).mean()*100) < 1e-8
    return success, after, steps


def check_effect(data, steps, entry, key):
    valid, carry = data["valid"], data["carry"]
    assert valid.dtype == carry.dtype == np.bool_ and carry.shape == valid.shape
    assert len(valid) >= steps.max()
    np.testing.assert_array_equal(valid, np.arange(len(valid))[:, None] < steps)
    for field, label in (("diff", "wheel"), ("route", "route")):
        delta = np.abs(data[field])
        assert delta.shape == (*valid.shape, 2) and np.isfinite(delta[valid]).all()
        peak = delta.max(-1)
        for suffix, mask in (("", valid), ("_carry", valid & carry)):
            stats = entry[label+suffix]
            active = (peak > 1e-5) & mask
            counts = dict(frames=mask.sum(), cases=mask.any(0).sum(),
                          changed_frames=active.sum(), changed_cases=active.any(0).sum(),
                          changed_axes=(delta[mask] > 1e-5).sum(), total_axes=2*mask.sum(),
                          above_001=((peak > .001) & mask).sum(), above_01=((peak > .01) & mask).sum())
            for name, count in counts.items():
                assert stats[name] == count, (key, label+suffix, name, count)
            if mask.any():
                np.testing.assert_allclose([stats["mean_peak"], stats["p95_peak"]],
                                           [peak[mask].mean(), np.percentile(peak[mask], 95)])
            else:
                assert stats["mean_peak"] is None and stats["p95_peak"] is None
    if key in ("T0", "C0") or key.endswith("-A"):
        assert entry["wheel"]["changed_frames"] == 0, key
    if key == "T0" or key.endswith("-A"):
        assert entry["route"]["changed_frames"] == 0, key
    if key.endswith("-B"):
        np.testing.assert_allclose(data["diff"][valid], data["route"][valid], atol=1e-6, rtol=0)


def check_training(root, key, spec, parent):
    changes = read(root / (key+"-changes.json"))
    actor = weights(root / (key+".pt"))
    assert actor.keys() == parent.keys() and all(torch.isfinite(p).all() for p in actor.values())
    assert {"planner."+k for k in changes} == {k for k in parent if k.startswith("planner.")}
    changed_drive = 0
    for name, row in changes.items():
        old = parent["planner."+name]
        assert torch.equal(actor["reference."+name], old) and torch.equal(parent["reference."+name], old)
        delta = (actor["planner."+name] - old).abs()
        assert row["trainable"] and row["n"] == delta.numel()
        assert int(delta.count_nonzero()) == row["changed"] and float(delta.max()) == row["maximum"], name
        if name.split(".")[0] in BRANCHES:
            changed_drive += row["changed"]
    if key.endswith("-A"):
        assert changed_drive == 0, key
    log = [json.loads(s) for s in (root / (key+".jsonl")).read_text(encoding="utf8").splitlines()]
    assert len(log) == spec["updates"] > 0
    cfg = read(root / (key+"-config.json"))
    assert cfg["authority"] == key[-1] and cfg["planner"]["mode"] == "full"
    assert cfg["ppo"]["num_steps_per_env"] == spec["horizon"]
    algo = cfg["ppo"]["algorithm"]
    batches = algo["num_learning_epochs"] * algo["num_mini_batches"]
    assert batches == 9
    elapsed = 0.
    for i, row in enumerate(log, 1):
        p = row["planner"]
        elapsed += row["seconds"]
        assert row["step"] == i and abs(row["time_s"] - elapsed) < 1e-6
        assert p["mode"] == "full" and p["steps"] == i*batches and p["max_ratio_error"] < 1e-12
        assert p["trainable"] == sum(r["n"] for r in changes.values())
        assert p["base_lr"] == row["lr"] > 0 and abs(p["planner_lr"]/row["lr"] - .1) < 1e-12
    return changed_drive


def audit(root):
    if not __debug__:
        raise RuntimeError("Run without Python -O for full validation")
    spec, report = read(root/"spec.json"), read(root/"summary.json")
    assert spec["seeds"] == [303, 404] and list(spec["modes"]) == list("ABC") and spec["dev"] == 221217
    assert spec["planner_ratio"] == .1 and spec["bound"] == .2 and spec["template"] == "C"
    assert (spec["cases"], spec["n"], spec["horizon"], spec["updates"]) == (96, 64, 24, 48)
    names = ["T0", "C0"] + [f"{s}-{m}" for s in spec["seeds"] for m in spec["modes"]]
    if set(report) != set(names):
        raise ValueError(f"Missing or unexpected evaluations: {sorted(set(report) ^ set(names))}")
    cfg = read(root/"303-A-config.json")["ppo"]
    for seed in spec["seeds"]:
        start = np.load(root/f"{seed}-A-start.npy")
        assert start.shape[0] == spec["n"] and np.isfinite(start).all()
        for mode in spec["modes"]:
            np.testing.assert_array_equal(np.load(root/f"{seed}-{mode}-start.npy"), start)
            assert read(root/f"{seed}-{mode}-config.json")["ppo"] == cfg
    parent = weights(root/"parent.pt")
    with np.load(root/"T0.npz") as base:
        paired = {k: base[k] for k in PAIRED}
    hits = {}
    print("key hits near cm grip fallAfter Air(grip/fallAfter/clean) driveParams frames(diff/route/total) carry(diff/route/total)")
    for key in names:
        entry, rows = report[key], read(root/(key+".json"))
        assert len(rows) == spec["cases"]
        with np.load(root/(key+".npz")) as data:
            for name, ref in paired.items():
                np.testing.assert_array_equal(data[name], ref, err_msg=key+" "+name)
            hits[key], after, steps = check_replay(data, rows, entry)
        with np.load(root/(key+"-effect.npz")) as effect:
            check_effect(effect, steps, entry, key)
        count = check_training(root, key, spec, parent) if key not in ("T0", "C0") else 0
        all_rows, air = entry["all"], entry["Air"]
        counts = [f"{entry['wheel'+s]['changed_frames']}/{entry['route'+s]['changed_frames']}/{entry['wheel'+s]['frames']}"
                  for s in ("", "_carry")]
        print(key, all_rows["hits"], all_rows["near"], round(all_rows["mean_best_cm"], 3),
              all_rows["grasp"], after.sum(), f"{air['grasp']}/{after[paired['task']=='Air'].sum()}/{air['clean']}",
              count, *counts)
    pairs = [("C0", "T0")]
    for seed in spec["seeds"]:
        a, b, c = (f"{seed}-{m}" for m in "ABC")
        pairs.extend(((a, "T0"), (b, "T0"), (c, "C0"), (b, a), (c, a), (c, b)))
    for key, ref in pairs:
        gain = np.flatnonzero(hits[key] & ~hits[ref]).tolist()
        loss = np.flatnonzero(~hits[key] & hits[ref]).tolist()
        print(key, "vs", ref, "+", gain, "-", loss)
    print("Audit passed")


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
