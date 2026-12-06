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
        audit_contacts = "chassis_hit_50hz" in data or "bilateral_area_cm2_50hz" in data
        if audit_contacts:
            hit_trace = data["chassis_hit_50hz"]
            area_trace = data["bilateral_area_cm2_50hz"]
            assert hit_trace.shape == area_trace.shape == box_pose.shape[:2]
            assert (
                hit_trace.dtype == bool
                and np.isfinite(area_trace).all()
                and (area_trace >= 0).all()
            )
        audit_armor = "armor_impulse_Ns" in data
        if audit_armor:
            names = list(data["load_groups"])
            groups = {
                name: names.index(name)
                for name in (
                    "left_forearm",
                    "right_forearm",
                    "left_upper",
                    "right_upper",
                    "torso_armor",
                    "wrist_end",
                    "bare_robot",
                    "chassis",
                    "ground",
                )
            }
            impulse, armor_area, weights = (
                data["armor_impulse_Ns"],
                data["armor_area_cm2"],
                data["box_weight_N"],
            )
            assert impulse.shape == (*box_pose.shape[:2], len(groups), 2)
            assert np.isfinite(impulse).all() and (impulse[..., 0] >= 0).all()
            assert np.isfinite(armor_area).all() and (armor_area >= 0).all()
            assert (weights > 0).all()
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
            contact_summary = {}
            if audit_contacts:
                hits, area = hit_trace[:steps, i], area_trace[:steps, i]
                airborne = height > 0.05
                loaded = airborne & (area > 0)
                contact_summary = dict(
                    chassis_touched=bool(hits.any()),
                    chassis_contact_steps=int(hits.sum()),
                    clear_carry=bool(passed and not hits.any()),
                    air_area_cm2=float(area[airborne].mean())
                    if airborne.any()
                    else 0.0,
                    grasp_area_cm2=float(area[loaded].mean()) if loaded.any() else 0.0,
                )
                for key, value in contact_summary.items():
                    if not np.isclose(row[key], value, atol=5e-4, rtol=1e-5):
                        raise AssertionError(f"案例 {i} 的 {key} 与回放不符")
            if audit_armor:
                air = height > 0.05
                load = impulse[:steps, i].astype(float)
                arm = [
                    groups[name]
                    for name in (
                        "left_forearm",
                        "right_forearm",
                        "left_upper",
                        "right_upper",
                    )
                ]
                armor = [*arm, groups["torso_armor"]]
                robot = [
                    *armor,
                    groups["wrist_end"],
                    groups["bare_robot"],
                    groups["chassis"],
                ]
                mean_force = (
                    load[air].mean(0) * 50 if air.any() else np.zeros_like(load[0])
                )
                dual = (load[:, arm[::2], 0].sum(1) > 2e-5) & (
                    load[:, arm[1::2], 0].sum(1) > 2e-5
                )
                duty = float(dual[air].mean()) if air.any() else 0.0
                wrist = bool(load[:, groups["wrist_end"], 0].any())
                share = mean_force[armor, 0].sum() / max(
                    1e-12, mean_force[robot, 0].sum()
                )
                support = mean_force[armor, 1].sum() / weights[i]
                audited = dict(
                    endpoint_loaded=wrist,
                    armor_bilateral_fraction=duty,
                    armor_normal_share=share,
                    armor_vertical_weight_fraction=support,
                    armor_area_cm2=float(armor_area[:steps, i][air].mean())
                    if air.any()
                    else 0.0,
                    armor_carry=bool(
                        contact_summary["clear_carry"]
                        and not wrist
                        and duty >= 0.9
                        and share >= 0.9
                        and support >= 0.8
                    ),
                )
                for key, value in audited.items():
                    if not np.isclose(row[key], value, atol=5e-4, rtol=1e-5):
                        raise AssertionError(f"案例 {i} 的盔甲载荷 {key} 与回放不符")
                # 分开计量运送距离与最终对齐。每次失去任一臂甲支撑都重新计程。
                segment = np.r_[False, air & dual, False]
                changes = np.flatnonzero(segment[1:] != segment[:-1]).reshape(-1, 2)
                best = 0.0
                for t0, t1 in changes:
                    forces = load[t0:t1].cumsum(0)
                    duration = 0.02 * np.arange(1, t1 - t0 + 1)
                    supported = (
                        forces[:, armor, 1].sum(1) >= 0.8 * weights[i] * duration
                    )
                    supported &= forces[:, armor, 0].sum(1) >= 0.9 * forces[
                        :, robot, 0
                    ].sum(1)
                    progress = (xyz[t0:t1, :2] - xyz[t0, :2]) @ axis
                    best = max(best, float(progress[supported].max(initial=0)))
                contact_summary.update(
                    audited,
                    armor_progress_m=best,
                    armor_transport=bool(
                        best >= 0.5
                        and not wrist
                        and not hits.any()
                        and not row["tipped"]
                    ),
                    mean_air_load_N={
                        name: dict(
                            normal=float(mean_force[g, 0]),
                            vertical=float(mean_force[g, 1]),
                        )
                        for name, g in groups.items()
                    },
                    armor_up_N=float(mean_force[armor, 1].sum()),
                    weight_N=float(weights[i]),
                    wrist_peak_20ms_N=float(load[:, groups["wrist_end"], 0].max() * 50),
                )
            items.append(
                {
                    "case": i,
                    **contact_summary,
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
        **(
            {"clear_carry": sum(x["clear_carry"] for x in items)}
            if audit_contacts
            else {}
        ),
        **(
            {
                "armor_carry": sum(x["armor_carry"] for x in items),
                "armor_transport": sum(x["armor_transport"] for x in items),
            }
            if audit_armor
            else {}
        ),
        "cases": items,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.folder), ensure_ascii=False, indent=2))
