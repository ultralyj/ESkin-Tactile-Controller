"""在原生 MuJoCo 4.0.1 中闭环运行固定的八个搬运场景，使用真实 PID。"""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
from scipy.spatial import cKDTree

from tacdex.armor import GROUPS, surface_groups, summarize
from tacdex.cloud import surface
from tacdex.inference import BoxController
from tacdex.model import ARMS, NOMINAL, build_model, wheels


def make_world(size, start, yaw, home):
    """按尺寸、地面起点和初始偏航生成独立原生模型与数据。"""
    model, _ = build_model(native_pid=True)
    data = mujoco.MjData(model)
    box, geom = model.body("box").id, model.geom("carton").id
    model.geom_size[geom] = size / 2
    model.geom_aabb[geom, 3:] = size / 2
    model.geom_rbound[geom] = np.linalg.norm(size) / 2
    mass = size.prod() / NOMINAL.prod()
    model.body_mass[box] = mass
    model.body_inertia[box] = mass * (np.sum(size**2) - size**2) / 12
    mujoco.mj_setConst(model, data)
    mujoco.mj_resetData(model, data)
    data.qpos[-7:-4] = start
    data.qpos[-4:] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    indices = [model.joint(k).qposadr[0] for k in ARMS]
    data.qpos[indices] = home
    data.act[model.actuator_actadr[2:]] = home
    data.ctrl[2:] = home
    mujoco.mj_forward(model, data)
    return model, data


def evaluate(checkpoint, cases, destination, device):
    """在独立刚体引擎中从地面起步，用两份点云和本体状态执行策略。

    Args:
        checkpoint: 训练检查点路径。
        cases: 固定 24 例评估生成的 replay.npz，取其中编号 8 至 15 的搬运目标。
        destination: 逐场景 JSON 输出路径。
        device: 神经网络推理设备，物理在原生 CPU 引擎中运行。
    """
    if mujoco.__version__ != "4.0.1":
        raise ValueError("原生对照需要 MuJoCo 4.0.1")
    with np.load(cases) as trace:
        if trace["size"].shape != (24, 3):
            raise ValueError("需要 --split fixed 的回放")
        size, start, goal, rotation, score, scoring_goal = [
            trace[key][8:16].copy()
            for key in (
                "size",
                "start",
                "goal",
                "rotation",
                "scoring_points",
                "scoring_goal",
            )
        ]
    n = len(size)
    controller = BoxController(checkpoint, n, device)
    home = controller.home.cpu().numpy()
    worlds = [make_world(size[i], start[i], 0.37 * i, home) for i in range(n)]
    model = worlds[0][0]
    base, box, geom = (
        model.body("base_link").id,
        model.body("box").id,
        model.geom("carton").id,
    )
    arm_q = [model.joint(k).qposadr[0] for k in ARMS]
    arm_v = [model.joint(k).dofadr[0] for k in ARMS]
    rng = torch.Generator(device="cpu").manual_seed(42)
    dimensions = torch.as_tensor(size)
    target_points = (
        surface(dimensions, generator=rng).numpy() @ rotation.transpose(0, 2, 1)
        + goal[:, None]
    )
    controller.set_target(target_points)
    goal_tree = [cKDTree(pts) for pts in scoring_goal]
    travel = goal[:, :2] - start[:, :2]
    direction = travel / np.linalg.norm(travel, axis=1, keepdims=True)
    chassis_geoms = {
        g
        for g in range(model.ngeom)
        if (name := model.body(model.geom_bodyid[g]).name) == "base_link"
        or name.startswith("link_")
        and "wheel" in name
    }
    eligible = {f"{side}_link{j}" for side in ("l", "r") for j in range(1, 7)}
    chassis_touched = np.zeros(n, bool)
    area_sum = np.zeros(n)
    air_count = np.zeros(n, int)
    surface_bins = np.rint(NOMINAL / 0.016).astype(int)
    prior = np.zeros((n, 14))
    streak = np.zeros(n, int)
    bilateral = np.zeros(n, int)
    airborne_steps = np.zeros(n, int)
    takeoff = start[:, :2].copy()
    done = np.zeros(n, bool)
    groups = surface_groups(model)
    loads = np.zeros((1000, n, len(GROUPS), 2))
    in_air = np.zeros((1000, n), bool)
    xy_trace = np.zeros((1000, n, 2))
    armor_area = np.zeros((1000, n))
    rows = [None] * n
    for tick in range(1000):
        points = surface(dimensions, generator=rng).numpy()
        prop, base_pos, yaw = [], [], []
        for i, (_, d) in enumerate(worlds):
            R = d.xmat[base].reshape(3, 3)
            a = np.arctan2(R[1, 0], R[0, 0])
            c, s = np.cos(a), np.sin(a)
            heading = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
            points[i] = points[i] @ d.xmat[box].reshape(3, 3).T + d.xpos[box]
            prop.append(
                np.r_[
                    d.qpos[arm_q],
                    d.qvel[arm_v],
                    d.qvel[:3] @ heading,
                    d.qvel[3:6],
                    R[2],
                    prior[i],
                ]
            )
            base_pos.append(d.xpos[base].copy())
            yaw.append(a)
        normalized = controller.act(
            points, np.stack(base_pos), np.array(yaw), np.stack(prop)
        )
        joint, forward, turn = (
            x.cpu().numpy() for x in controller.physical_targets(normalized)
        )
        prior = normalized.cpu().numpy()
        left, right = wheels(forward, turn)
        for i, (m, d) in enumerate(worlds):
            if done[i]:
                continue
            d.ctrl[:2] = [right[i], left[i]]
            d.ctrl[2:] = joint[i]
            for _ in range(10):
                mujoco.mj_step(m, d)
                pairs = d.contact.geom
                for cid in np.flatnonzero((pairs == geom).any(1)):
                    pair = pairs[cid]
                    other = pair[0] if pair[1] == geom else pair[1]
                    sign = 1 if pair[1] == geom else -1
                    force = np.empty(6)
                    mujoco.mj_contactForce(m, d, int(cid), force)
                    if force[0] > 0.001:
                        loads[tick, i, groups[other], 0] += 0.002 * force[0]
                        loads[tick, i, groups[other], 1] += (
                            0.002
                            * sign
                            * (force[:3] @ d.contact[cid].frame.reshape(3, 3)[:, 2])
                        )
                touched = (pairs == geom).any(1) & (d.contact.dist <= 0)
                if touched.any() and np.isin(pairs[touched], list(chassis_geoms)).any():
                    chassis_touched[i] = True
            mujoco.mj_kinematics(m, d)
            center = d.xpos[box]
            orientation = d.xmat[box].reshape(3, 3)
            xy_trace[tick, i] = center[:2]
            height = center[2] - np.abs(orientation[2]) @ (size[i] / 2)
            if height > 0.05:
                if not airborne_steps[i]:
                    takeoff[i] = center[:2]
                airborne_steps[i] += 1
            else:
                airborne_steps[i] = 0
            progress = (
                float((center[:2] - takeoff[i]) @ direction[i])
                if airborne_steps[i]
                else 0.0
            )
            cloud = score[i] @ orientation.T + center
            error = (
                cKDTree(cloud).query(scoring_goal[i])[0].mean()
                + goal_tree[i].query(cloud)[0].mean()
            ) / 2
            sides = set()
            loaded_sides = set()
            cells = {}
            shell_cells = {}
            shell_sides = set()
            for cid, contact in enumerate(d.contact):
                if geom in (contact.geom1, contact.geom2) and contact.dist <= 0.0005:
                    other = contact.geom2 if contact.geom1 == geom else contact.geom1
                    name = m.body(m.geom_bodyid[other]).name
                    sides.add(name[:2])
                    if name not in eligible or contact.dist > 0:
                        continue
                    force = np.empty(6)
                    mujoco.mj_contactForce(m, d, cid, force)
                    if force[0] <= 0.001:
                        continue
                    loaded_sides.add(name[:2])
                    loc = orientation.T @ (contact.pos - center)
                    axis = int(np.argmin(np.abs(np.abs(loc) - size[i] / 2)))
                    u, v = (axis + 1) % 3, (axis + 2) % 3
                    tile = np.clip(
                        ((loc / size[i] + 0.5) * surface_bins).astype(int),
                        0,
                        surface_bins - 1,
                    )
                    cells[axis, loc[axis] >= 0, tile[u], tile[v]] = (
                        10000
                        * size[i, u]
                        * size[i, v]
                        / (surface_bins[u] * surface_bins[v])
                    )
                    if groups[other] < 4:
                        cell = (axis, loc[axis] >= 0, tile[u], tile[v])
                        shell_cells[cell] = cells[cell]
                        shell_sides.add(groups[other] % 2)
            in_air[tick, i] = height > 0.05
            armor_area[tick, i] = (
                sum(shell_cells.values()) if len(shell_sides) == 2 else 0
            )
            if height > 0.05:
                air_count[i] += 1
                if len(loaded_sides) == 2:
                    area_sum[i] += sum(cells.values())
            tipped = d.xmat[base, -1] < np.cos(np.deg2rad(48))
            streak[i] = streak[i] + 1 if error < 0.02 else 0
            bilateral[i] = bilateral[i] + int({"l_", "r_"} <= sides) if streak[i] else 0
            done[i] = streak[i] >= 25 or tipped
            rows[i] = {
                "case": 8 + i,
                "chassis_touched": bool(chassis_touched[i]),
                "air_area_cm2": area_sum[i] / max(1, air_count[i]),
                "seconds": (tick + 1) * 0.02,
                "error_m": float(error),
                "height_m": float(height),
                "progress_m": progress,
                "bilateral_steps": int(bilateral[i]),
                "tipped": bool(tipped),
                "carried_to_goal": bool(
                    streak[i] >= 25
                    and airborne_steps[i] >= 25
                    and progress >= 0.5
                    and not tipped
                ),
            }
        if done.all():
            break
    for i, row in enumerate(rows):
        steps = round(row["seconds"] * 50)
        row.update(
            summarize(
                loads[:steps, i],
                armor_area[:steps, i],
                in_air[:steps, i],
                row["carried_to_goal"] and not row["chassis_touched"],
                worlds[i][0].body_mass[box] * 9.81,
            )
        )
        # 原生引擎以每拍两侧实际承载截取连续段，从段首向目标的投影独立计程。
        load = loads[:steps, i]
        dual = (load[:, 0, 0] + load[:, 2, 0] > 2e-5) & (
            load[:, 1, 0] + load[:, 3, 0] > 2e-5
        )
        held = np.r_[False, in_air[:steps, i] & dual, False]
        best = 0.0
        weight = worlds[i][0].body_mass[box] * 9.81
        for t0, t1 in np.flatnonzero(held[1:] != held[:-1]).reshape(-1, 2):
            forces = load[t0:t1].cumsum(0)
            supported = forces[:, :5, 1].sum(1) >= 0.8 * weight * 0.02 * np.arange(
                1, t1 - t0 + 1
            )
            supported &= forces[:, :5, 0].sum(1) >= 0.9 * forces[:, :8, 0].sum(1)
            net = (xy_trace[t0:t1, i] - xy_trace[t0, i]) @ direction[i]
            best = max(best, float(net[supported].max(initial=0)))
        row.update(
            armor_progress_m=best,
            armor_transport=bool(
                best >= 0.5
                and not (
                    row["endpoint_loaded"] or row["chassis_touched"] or row["tipped"]
                )
            ),
        )
    payload = {
        "armor_carry": sum(r["armor_carry"] for r in rows),
        "armor_transport": sum(r["armor_transport"] for r in rows),
        "endpoint_incidents": sum(r["endpoint_loaded"] for r in rows),
        "mujoco": mujoco.__version__,
        "checkpoint": str(checkpoint),
        "count": n,
        "verified": sum(row["carried_to_goal"] for row in rows),
        "clear_carry": sum(
            row["carried_to_goal"] and not row["chassis_touched"] for row in rows
        ),
        "chassis_incidents": int(chassis_touched.sum()),
        "mean_air_area_cm2": float(np.mean([row["air_area_cm2"] for row in rows])),
        "cases": rows,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2))
    print(f"原生 MuJoCo 搬运 {payload['verified']}/{n}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("fixed_replay", type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--device", default="cpu")
    args = cli.parse_args()
    evaluate(args.checkpoint, args.fixed_replay, args.out, args.device)
