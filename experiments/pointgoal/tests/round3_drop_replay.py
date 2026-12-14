"""Version 1.0. Diagnose box drops from the fixed and unseen round-2 replays."""

import argparse
import json
from pathlib import Path

import numpy as np


HZ = 50
ARMS = ("left_forearm", "right_forearm", "left_upper", "right_upper")
WINDOWS = (("pre_400_200ms", -20, -10), ("pre_200_100ms", -10, -5),
           ("pre_100_0ms", -5, 0), ("at_frame", 0, 1), ("post_20_100ms", 1, 6))


def load_split(root, label, expected_split):
    folders = [p.parent for p in root.rglob("evaluation.json")
               if label in p.relative_to(root).parts and (p.parent / "replay.npz").is_file()]
    candidates = []
    for folder in folders:
        report = json.loads((folder / "evaluation.json").read_text(encoding="utf-8-sig"))
        if report["split"] == expected_split:
            candidates.append((folder, report))
    if len(candidates) != 1:
        raise ValueError(f"Expected one {expected_split} replay under {root}/{label}, found {folders}")
    folder, report = candidates[0]
    keys = ("box_pose_50hz", "armor_impulse_Ns", "load_groups", "size",
            "box_weight_N", "seconds", "goal", "start")
    with np.load(folder / "replay.npz", allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in keys}
    pose = arrays["box_pose_50hz"]
    names = arrays["load_groups"].astype(str).tolist()
    t, n, width = pose.shape
    if (width != 12 or arrays["armor_impulse_Ns"].shape != (t, n, len(names), 2)
            or arrays["size"].shape != (n, 3) or arrays["box_weight_N"].shape != (n,)
            or arrays["seconds"].shape != (n,) or len(set(names)) != len(names)
            or sorted(row["case"] for row in report["cases"]) != list(range(n))):
        raise ValueError(f"Inconsistent replay dimensions in {folder}")
    return folder, report, arrays, {name: i for i, name in enumerate(names)}


def trajectory(row, data, group):
    case = row["case"]
    steps = round(row["seconds"] * HZ)
    if not 0 < steps <= len(data["box_pose_50hz"]) or steps != round(data["seconds"][case] * HZ):
        raise ValueError(f"Invalid episode duration in case {case}")
    pose = data["box_pose_50hz"][:steps, case].astype(float)
    force = data["armor_impulse_Ns"][:steps, case].astype(float) * HZ
    weight = float(data["box_weight_N"][case])
    if not (np.isfinite(pose).all() and np.isfinite(force).all() and np.isfinite(weight) and weight > 0):
        raise ValueError(f"Invalid pose, load or weight in case {case}")
    clearance = pose[:, 2] - abs(pose[:, 9:12]) @ (data["size"][case] / 2)
    vz = np.diff(pose[:, 2], prepend=np.nan) * HZ
    arm = force[:, [group[name] for name in ARMS]]
    left, right = arm[:, 0] + arm[:, 2], arm[:, 1] + arm[:, 3]
    torso = force[:, group["torso_armor"]]
    armor = left + right + torso
    ground = force[:, group["ground"]]
    channels = dict(left_normal_N=left[:, 0], right_normal_N=right[:, 0],
                    left_up_N=left[:, 1], right_up_N=right[:, 1],
                    torso_up_N=torso[:, 1], armor_up_over_weight=armor[:, 1] / weight,
                    ground_up_N=ground[:, 1], clearance_m=clearance, com_vz_m_s=vz)
    air = clearance > 0.05
    lifted = np.maximum.accumulate(air)
    near = lifted & (clearance < 0.012)
    direction = data["goal"][case, :2] - data["start"][case, :2]
    progress = 0.0
    if row["task"] == "Carry":
        length = np.linalg.norm(direction)
        if length <= 0:
            raise ValueError(f"Carry case {case} has no horizontal goal displacement")
        axis = direction / length
        robot_normal = armor[:, 0] + force[:, [group[name] for name in
                                  ("wrist_end", "bare_robot", "chassis")], 0].sum(axis=1)
        dual_air = air & (left[:, 0] > 0.001) & (right[:, 0] > 0.001)
        edges = np.flatnonzero(np.diff(np.r_[False, dual_air, False]))
        for start, stop in edges.reshape(-1, 2):
            segment = slice(start, stop)
            total = armor[segment].cumsum(axis=0)
            supported = total[:, 1] >= 0.8 * weight * np.arange(1, stop-start+1)
            supported &= total[:, 0] >= 0.9 * robot_normal[segment].cumsum()
            distance = (pose[segment, :2] - pose[start, :2]) @ axis
            progress = max(progress, float(distance[supported].max(initial=0)))
    def first(mask):
        indices = np.flatnonzero(mask)
        return int(indices[0]) if indices.size else None

    info = dict(case=case, task=row["task"], dropped=bool(row["dropped"]), weight_N=weight,
                carried_to_goal=bool(row["carried_to_goal"]),
                armor_transport=bool(progress >= 0.5 and not row["endpoint_loaded"]
                                     and not row["chassis_touched"] and not row["tipped"]),
                armor_progress_m=progress, episode_frames=steps)
    return info, channels, first(air), first(near), first(near & (vz < -0.25))


def summarize(channels, indices):
    if not len(indices):
        return None
    result = dict(frames=int(len(indices)))
    for name, values in channels.items():
        samples = values[indices]
        valid = samples[np.isfinite(samples)]
        result[name] = float(valid.mean()) if valid.size else None
    return result


def windows(channels, frame):
    if frame is None:
        return None
    steps = len(channels["clearance_m"])
    if not 0 <= frame < steps:
        return None
    return {label: summarize(channels, np.arange(max(0, frame+a), min(steps, frame+b)))
            for label, a, b in WINDOWS}


def analyze(root, label, split):
    folder, report, data, group = load_split(root, label, split)
    rows, fixed_reference, reference_lift = [], None, None
    for row in report["cases"]:
        if not row["dropped"] and not (split == "fixed" and row["case"] in (8, 14, 15)):
            continue
        info, channels, lifted, touchdown, velocity_match = trajectory(row, data, group)
        if split == "fixed" and row["case"] == 14:
            fixed_reference, reference_lift = channels, lifted
        def seconds(frame):
            return (frame + 1) / HZ if frame is not None else None
        info.update(lift_frame=lifted, lift_s=seconds(lifted), near_floor_frame=touchdown,
                    near_floor_s=seconds(touchdown), velocity_proxy_frame=velocity_match,
                    velocity_proxy_s=seconds(velocity_match),
                    mean_air=summarize(channels, np.flatnonzero(channels["clearance_m"] > 0.05)),
                    near_floor_windows=windows(channels, touchdown))
        if velocity_match is not None and velocity_match != touchdown:
            info["velocity_proxy_windows"] = windows(channels, velocity_match)
        rows.append(info)
    if split == "fixed":
        for info in rows:
            if info["case"] in (8, 15) and reference_lift is not None and info["near_floor_frame"] is not None:
                aligned = reference_lift + info["near_floor_frame"] - info["lift_frame"]
                info["case14_at_same_elapsed_time_since_lift"] = dict(
                    frame=aligned, windows=windows(fixed_reference, aligned))
    return dict(folder=str(folder), checkpoint=report.get("checkpoint"), split=split,
                dropped_total=sum(bool(row["dropped"]) for row in report["cases"]), cases=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("round2_root", type=Path)
    parser.add_argument("new_json", type=Path)
    args = parser.parse_args()
    result = dict(version="1.0", hz=HZ,
                  event="First end-of-step clearance below 1.2 cm after clearance above 5 cm. "
                        "The velocity proxy also requires backward 20 ms COM velocity below -0.25 m/s. "
                        "Online drop uses simulator velocity, which is not saved. Frame 0 ends at 0.02 s.",
                  loads="Window means. Each force is the preceding 20 ms impulse divided by 0.02 s. "
                        "Up is positive on the box. Armor includes both arms and torso. "
                        "Ground contact can precede or follow the near-floor frame.",
                  fixed=analyze(args.round2_root, "iter-10", "fixed"),
                  unseen=analyze(args.round2_root, "unseen-candidate", "unseen"))
    with args.new_json.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")
    for split in ("fixed", "unseen"):
        data = result[split]
        print(f"{split}: {data['dropped_total']} dropped")
        for case in data["cases"]:
            if not ((split == "fixed" and case["case"] in (8, 14, 15))
                    or (split == "unseen" and case["armor_transport"] and case["dropped"])):
                continue
            print(f"  #{case['case']} lift={case['lift_s']}s near-floor={case['near_floor_s']}s "
                  f"velocity-proxy={case['velocity_proxy_s']}s transport={case['armor_transport']}")
            stats = {"air": case["mean_air"], **(case["near_floor_windows"] or {})}
            control = case.get("case14_at_same_elapsed_time_since_lift", {}).get("windows") or {}
            stats.update({f"case14_{key}": value for key, value in control.items()})
            for name, sample in stats.items():
                if sample:
                    print(f"    {name:20s} N[L,R]={sample['left_normal_N']:.2f},{sample['right_normal_N']:.2f} "
                          f"up[L,R]={sample['left_up_N']:.2f},{sample['right_up_N']:.2f} "
                          f"armor/W={sample['armor_up_over_weight']:.3f} floorUp={sample['ground_up_N']:.2f}")


if __name__ == "__main__":
    main()
