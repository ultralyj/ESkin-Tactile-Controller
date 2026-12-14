"""Replay the paired 26491 trajectories on CPU. Times are post-step, in seconds."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from offline_carry import write_new


ARCHIVE = Path(__file__).resolve().parents[2] / "eskin-l40-v1/runs/round4-grip-26491/frozen"
HZ = 50
WINDOW = 25


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def segments(mask):
    edges = np.diff(np.r_[False, mask, False].astype(int))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def point_score(local, target, xyz, rotation):
    # Query in each cloud's own frame so both trees can be reused for all poses.
    observed = local @ rotation.transpose(0, 2, 1) + xyz[:, None, :]
    target_local = (target - xyz[:, None, :]) @ rotation
    forward = cKDTree(target).query(observed)[0].mean(axis=1)
    reverse = cKDTree(local).query(target_local)[0].mean(axis=1)
    return (forward + reverse) / 2


def load_case(folder, case):
    evaluation = read_json(folder / "evaluation.json")
    row, = [r for r in evaluation["cases"] if r["case"] == case and r["task"] == "Carry"]
    with np.load(folder / "replay.npz") as z, np.load(folder / "diagnostics_50hz.npz") as d:
        n = round(row["seconds"] * HZ)
        require(0 < n <= z["box_pose_50hz"].shape[0] and np.isclose(z["seconds"][case], row["seconds"]),
                f"{folder}: invalid case duration")
        require(read_json(folder / "trace_schema.json")["hz"] == HZ, "Unexpected trace rate")
        names = list(z["load_groups"])
        force = z["armor_impulse_Ns"][:n, case, :, 1].astype(float) * HZ
        pose = z["box_pose_50hz"][:n, case].astype(float)
        data = {key: z[key][case].astype(float) for key in
                ("scoring_points", "scoring_goal", "rotation", "start", "goal", "size", "box_weight_N")}
        data.update(xyz=pose[:, :3], rot=pose[:, 3:].reshape(-1, 3, 3),
                    forearms=force[:, [names.index("left_forearm"), names.index("right_forearm")]],
                    chassis=z["chassis_hit_50hz"][:n, case], dropped=d["dropped_latched"][:n, case],
                    row=row, profile=read_json(folder / "profiles.json"))
    goal_points = data["scoring_points"] @ data["rotation"].T + data["goal"]
    np.testing.assert_allclose(goal_points, data["scoring_goal"], atol=1e-6)
    data["score"] = point_score(data["scoring_points"], data["scoring_goal"], data["xyz"], data["rot"])
    require(abs(data["score"][-1] - row["error_m"]) < 1e-5, f"{folder}: terminal score disagrees")
    require(bool(data["dropped"][-1]) == row["dropped"], f"{folder}: drop flag disagrees")
    return data


def pair(archive, split, case):
    original, slow = [load_case(archive / branch / split, case) for branch in ("original", "slow")]
    for key in ("scoring_points", "scoring_goal", "rotation", "start", "goal", "size", "box_weight_N"):
        np.testing.assert_array_equal(original[key], slow[key])
    p, q = original["profile"], slow["profile"]
    require(p["checkpoint"] == q["checkpoint"] and p["armor"] == q["armor"], "Different policies")
    expected = np.array(p["grasp"])
    expected[7] *= 0.8
    np.testing.assert_allclose(expected, q["grasp"], rtol=1e-7)
    return original, slow


def describe_pose(d, i):
    xyz, rotation = d["xyz"][i], d["rot"][i]
    direction = d["goal"] - d["start"]
    direction[2] = 0
    direction /= np.linalg.norm(direction)
    axes = np.stack((direction, [-direction[1], direction[0], 0], [0, 0, 1]))
    offsets = axes @ (xyz - d["goal"])
    angle = np.arccos(np.clip((np.trace(d["rotation"].T @ rotation) - 1) / 2, -1, 1))
    return {"time_s": (i + 1) / HZ, "point_error_cm": 100 * d["score"][i],
            "along_cross_z_cm": (100 * offsets).tolist(), "rotation_error_deg": np.degrees(angle)}, axes


def alignment(d):
    runs = segments(d["score"] < 0.02)
    require(bool(runs), "No 2 cm alignment event")
    start, stop = runs[0]
    last = min(start + WINDOW, len(d["score"]))
    out = {"strict": d["row"]["armor_carry"], "inside_run_lengths": [int(b-a) for a, b in runs],
           "aligned_window": [describe_pose(d, i)[0] for i in range(start, last)]}
    exits = []
    for _, stop in runs:
        if stop == len(d["score"]):
            continue
        pose, axes = describe_pose(d, stop)
        xyz, rotation = d["xyz"][stop], d["rot"][stop]
        shift = xyz - d["goal"]
        scores = {}
        for key, axis in zip(("along", "cross", "z"), axes):
            corrected = xyz - axis * (axis @ shift)
            scores[key] = float(100 * point_score(d["scoring_points"], d["scoring_goal"],
                                                  corrected[None], rotation[None])[0])
        scores["rotation"] = float(100 * point_score(d["scoring_points"], d["scoring_goal"],
                                                    xyz[None], d["rotation"][None])[0])
        exits.append(dict(pose, score_cm_if_corrected=scores))
    out["exits"] = exits
    if exits:
        out["first_exit"] = exits[0]
    return out


def support_window(d, end):
    start = end - WINDOW
    require(0 <= start < end <= len(d["score"]), "Incomplete 0.5 s window")
    sl = slice(start, end)
    distance = np.linalg.norm(d["xyz"][sl, :2] - d["goal"][:2], axis=1)
    force = d["forearms"][sl]
    hits = np.flatnonzero(d["chassis"][sl])
    return {"sample_times_s": [(start + 1) / HZ, end / HZ], "frames": WINDOW,
            "xy_cm_start_min_end": (100 * distance[[0, distance.argmin(), -1]]).tolist(),
            "point_error_cm_start_end": (100 * d["score"][sl][[0, -1]]).tolist(),
            "frames_xy_below_6cm": int(np.sum(distance < 0.06)),
            "mean_left_right_up_N": force.mean(axis=0).tolist(),
            "mean_forearm_up_per_weight": force.sum(axis=1).mean() / d["box_weight_N"],
            "chassis_contact_frames": len(hits),
            "first_chassis_hit_in_window_s": (start + int(hits[0]) + 1) / HZ if len(hits) else None}


def diagnose(archive):
    a14, b14 = pair(archive, "fixed", 14)
    a47, b47 = pair(archive, "unseen", 47)
    drop = np.flatnonzero(a47["dropped"])
    require(len(drop) > 0 and not b47["dropped"].any(), "Case 47 drop contrast not reproduced")
    i = int(drop[0])
    end = min(i, len(b47["score"]))
    return {"version": "1.1", "source_job": 26491, "operation": "offline_trajectory_diagnosis",
            "new_ppo_updates": 0, "fixed_14": {"original": alignment(a14), "slow": alignment(b14)},
            "unseen_47": {"original_first_drop_s": (i + 1) / HZ, "box_weight_N": float(a47["box_weight_N"]),
                          "original_strict": a47["row"]["armor_carry"], "slow_strict": b47["row"]["armor_carry"],
                          "original_pre_drop": support_window(a47, i),
                          "paired_original": support_window(a47, end), "paired_slow": support_window(b47, end),
                          "slow_final": support_window(b47, len(b47["score"]))}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = json.dumps(diagnose(args.archive), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.out:
        write_new(args.out, result.encode("utf-8"))
        print(args.out)
    else:
        print(result, end="")
