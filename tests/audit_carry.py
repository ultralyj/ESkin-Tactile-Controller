"""从保存的 50 Hz 刚体姿态独立复算搬运终点，输出逐例物理证据。"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def audit(folder):
    """复算连续持稳期间的厘米误差、离地高度、悬空位移和双臂接触。

    Args:
        folder: 含 evaluation.json 与 replay.npz 的评估输出目录。

    Returns:
        每个长距离搬运案例的独立结论，以及成功总数。
    """
    report = json.loads((folder / "evaluation.json").read_text())
    items = []
    with np.load(folder / "replay.npz") as data:
        # NPZ 按数组压缩；回合循环前展开一次完整轨迹。
        box_pose = data["box_pose_50hz"]
        contact = data["arm_contact_50hz"]
        for row in report["cases"]:
            if row["task"] != "Carry":
                continue
            i = row["case"]
            steps = round(row["seconds"] * 50)
            state = box_pose[:steps, i].astype(float)
            xyz, rot = state[:, :3], state[:, 3:].reshape(-1, 3, 3)
            height = xyz[:, 2] - np.abs(rot[:, 2]) @ (data["size"][i] / 2)
            displacement = data["goal"][i, :2] - data["start"][i, :2]
            axis = displacement / np.linalg.norm(displacement)
            ground = np.flatnonzero(height <= 0.05)
            first_air = ground[-1] + 1 if ground.size else 0
            along = (xyz[-1, :2] - xyz[min(first_air, steps - 1), :2]) @ axis
            observed = (
                data["scoring_points"][i].astype(float) @ np.swapaxes(rot[-25:], 1, 2)
                + xyz[-25:, None]
            )
            wanted = data["scoring_goal"][i].astype(float)
            goal_tree = cKDTree(wanted)
            errors = []
            for cloud in observed:
                left = goal_tree.query(cloud)[0].mean()
                right = cKDTree(cloud).query(wanted)[0].mean()
                errors.append((left + right) * 0.5)
            passed = bool(
                steps - first_air >= 25
                and along >= 0.5
                and max(errors) < 0.02
                and not row["tipped"]
            )
            if passed != bool(row["carried_to_goal"]):
                raise AssertionError(f"案例 {i} 与在线计分不符")
            if abs(errors[-1] - row["error_m"]) > 0.0001:
                raise AssertionError(f"案例 {i} 的终点误差与评分记录不符")
            both = contact[max(0, steps - 25) : steps, i].all(axis=1)
            items.append(
                {
                    "case": i,
                    "carried_to_goal": passed,
                    "progress_m": float(along),
                    "goal_error_m": errors[-1],
                    "hold_max_error_m": max(errors),
                    "hold_min_clearance_m": float(min(height[-25:])),
                    "bilateral_steps": int(both.sum()),
                }
            )
    return {
        "split": report["split"],
        "count": len(items),
        "verified": sum(item["carried_to_goal"] for item in items),
        "cases": items,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.folder), ensure_ascii=False, indent=2))
