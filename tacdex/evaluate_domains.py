"""固定留出任务下，评估实际碰撞体、随机动力学和不同起始及目标位姿。"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from .armor import summarize
from .cloud import box_rotation
from .deployment import load_policy
from .env import BoxEnv
from .inference import BoxController
from .evaluate import render
from .objects import KINDS, dimensions, quaternion, support_height


def scenarios(env, skip):
    """返回世界系固定场景和分组，所有形状共享起点方位与目标位移的采样。"""
    seq = torch.quasirandom.SobolEngine(16, scramble=True, seed=42)
    seq.fast_forward(skip)
    u = seq.draw(env.num_envs).to(env.device)
    group = env.ids % 5
    size = dimensions(env.kind, u[:, :3])
    yaw = (2 * u[:, 3] - 1) * math.pi
    h = 2 * math.pi * u[:, 4]
    start = torch.stack((h.cos(), h.sin(), h * 0), 1) * (0.98 + 0.62 * u[:, 5:6])
    roll0 = torch.where(
        group == 2,
        0.5 * math.pi,
        torch.where(group == 3, (0.12 + 0.32 * u[:, 6]) * torch.sign(u[:, 7] - 0.5), 0),
    )
    start[:, 2] = (
        support_height(env.kind, size, box_rotation(roll0, 0 * yaw, yaw)) + 0.0001
    )
    goal = start.clone()
    move = u[:, 8] * 2 * math.pi
    goal[:, :2] += torch.stack((move.cos(), move.sin()), 1) * (0.7 + 0.40 * u[:, 9:10])
    tilt = (0.15 + 0.42 * u[:, 10]) * torch.sign(u[:, 11] - 0.5)
    roll = torch.where(
        (group == 2) | (group == 1), tilt, torch.where(group == 4, math.pi / 2, 0)
    )
    pitch = torch.where((group == 2) | (group == 1), 0.24 * (2 * u[:, 12] - 1), 0)
    rot = box_rotation(roll, pitch, yaw + (2 * u[:, 13] - 1) * math.pi / 3)
    goal[:, 2] = support_height(env.kind, size, rot) + 0.10 + 0.24 * u[:, 14]
    return (size, start, quaternion(roll0, 0 * yaw, yaw), goal, rot), group


def tilt_scenarios(env, skip, angles):
    """配对倾角试验。箱体从直立起抱，目标按指定度数沿俯仰或滚转倾斜。"""
    if (
        env.kind != "box"
        or not angles
        or len(set(angles)) != len(angles)
        or not all(0 <= angle <= 90 for angle in angles)
    ):
        raise ValueError("倾角分组仅适用于箱体，需指定 0–90° 范围内互不重复的角度")
    (size, start, initial, goal, original_goal), _ = scenarios(env, skip)
    group = env.ids % len(angles)
    yaw = 2 * torch.atan2(initial[:, 3], initial[:, 0])
    zero = torch.zeros_like(yaw)
    start[:, 2] = size[:, 2] / 2 + 0.0001
    orientation = quaternion(zero, zero, yaw)
    goal_yaw = torch.atan2(original_goal[:, 1, 0], original_goal[:, 0, 0])
    phase = env.ids // len(angles)
    tilt = size.new_tensor(angles)[group] * math.pi / 180
    sign = torch.where(phase % 2 == 0, 1.0, -1.0)
    use_roll = phase % 4 < 2
    roll = torch.where(use_roll, tilt * sign, zero)
    pitch = torch.where(use_roll, zero, tilt * sign)
    rotation = box_rotation(roll, pitch, goal_yaw)
    goal[:, 2] = support_height("box", size, rotation) + 0.14 + 0.14 * (phase % 11) / 10
    return (size, start, orientation, goal, rotation), group


@torch.inference_mode()
def evaluate(
    checkpoint,
    kind,
    out,
    count=160,
    skip=49856,
    adaptive=False,
    video=False,
    recovery=False,
    pedestal=False,
    pedestal_clearance=None,
    com_shift=None,
    tilt_degrees=None,
    ground_friction=None,
):
    """从点云控制接口逐拍驱动指定物体，输出逐例实际受力、持稳和碰撞结果。"""
    cfg = load_policy(checkpoint)["config"]["env"]
    adaptive = adaptive or cfg.get("adaptive", False)
    recovery = recovery or cfg.get("recovery", False)
    if com_shift is None:
        com_shift = cfg.get("com_shift", 0.0)
    if ground_friction is None:
        ground_friction = cfg.get("ground_friction")
    env = BoxEnv(
        count,
        seed=42,
        kind=kind,
        primitives=True,
        adaptive=adaptive,
        recovery=recovery,
        pedestal=pedestal,
        com_shift=com_shift,
        ground_friction=ground_friction,
        randomize=True,
        auto_reset=False,
        geometry="cartesian",
        alignment_reward=True,
        monitor_contacts=True,
        grasp_profile=cfg["grasp_profile"],
        armor_profile=cfg["armor_profile"],
    )
    controller = BoxController(checkpoint, count, env.device)
    controller.observer.primitives = True
    controller.observer.adaptive = adaptive
    controller.observer.recovery = recovery
    if tilt_degrees is None:
        cases, group = scenarios(env, skip)
        labels = (
            "upright",
            "tilt_goal",
            "side_start_tilt_goal",
            "tilt_start",
            "side_goal",
        )
    else:
        cases, group = tilt_scenarios(env, skip, tilt_degrees)
        labels = tuple(f"{angle:g}deg" for angle in tilt_degrees)
    if pedestal_clearance is not None and not pedestal:
        raise ValueError("台面相对目标高度需要启用取物台")
    if pedestal:
        seq = torch.quasirandom.SobolEngine(1, scramble=True, seed=42)
        seq.fast_forward(skip)
        u = seq.draw(count).to(env.device).flatten()
        height = 0.18 + 0.14 * u
        if pedestal_clearance is not None:
            low, high = pedestal_clearance
            if not 0.05 < low <= high:
                raise ValueError("相对台面目标净空须大于 5 cm，单位 m")
            cases[3][:, 2] = (
                support_height(kind, cases[0], cases[4]) + low + (high - low) * u
            )

        cases[1][:, 2] += height
        cases[3][:, 2] += height
        cases = (*cases, height)
    env.reset(env.ids, cases)
    initial_orientation = env.p.q[:, -4:].clone()
    env.set_target(env.target_world.clone())
    controller.set_target(env.target_world.clone())
    obs = env.get_observations()
    p = env.p
    axis = torch.nn.functional.normalize(cases[3][:, :2] - cases[1][:, :2], dim=1)
    landed = env.held.clone()
    ended = torch.full_like(env.streak, env.max_episode_length)
    active = ~landed
    hit = landed.clone()
    carried = landed.clone()
    dropped = landed.clone()
    previous_air = landed.clone()
    takeoff = cases[1][:, :2].clone()
    frames = []
    positions = []
    records = []
    areas = []
    airborne = []
    streak = env.streak.clone()
    max_air = torch.zeros_like(env.max_height)
    tip = landed.clone()
    took_off = landed.clone()
    best_air_error = torch.full_like(env.max_height, torch.inf)
    best_hold = torch.zeros_like(env.streak)
    final_error = torch.zeros_like(env.max_height)
    max_clearance = torch.zeros_like(env.max_height)
    for t in range(env.max_episode_length):
        current = obs["cloud"][:, 0, :, :3]
        target = obs["cloud"][:, 1, :, :3]
        action = controller.act_local(current, target, obs["proprio"])
        obs, _, terminal, extra = env.step(action)
        m = extra["metrics"]
        air = m["height_m"] > (0.05 + env.pedestal_height)
        xy = p.pos[:, p.box, :2]
        takeoff = torch.where((air & ~previous_air)[:, None], xy, takeoff)
        progress = ((xy - takeoff) * axis).sum(1)
        max_air = torch.maximum(max_air, torch.where(active & air, progress, 0.0))
        streak = torch.where(air & (env.streak > 0), streak + 1, 0)
        carried |= active & (streak >= 25) & (progress >= 0.5) & ~env.tipped
        took_off |= active & air
        best_air_error = torch.where(
            active & air, torch.minimum(best_air_error, m["error_m"]), best_air_error
        )
        best_hold = torch.maximum(best_hold, torch.where(active & air, streak, 0))
        final_error = torch.where(active, m["error_m"], final_error)
        max_clearance = torch.maximum(
            max_clearance, torch.where(active, m["height_m"], 0.0)
        )
        hit |= active & m["chassis_hit"].bool()
        fallen = env.dropped
        if pedestal:
            fallen = took_off & (m["height_m"] < 0.012) & (p.v[:, -4] < -0.25)
        dropped |= active & fallen
        tip |= active & env.tipped
        positions.append(xy.clone())
        if video and t % 4 == 0:
            frames.append(p.q.clone())
        records.append(p.armor.tensor.clone())
        areas.append(m["armor_area_cm2"])
        airborne.append(air)
        ended[active & terminal] = t + 1
        active &= ~terminal
        previous_air = air
        if not active.any():
            break
    if p.history_t.any() or not torch.isfinite(p.q).all():
        raise RuntimeError("随机化评估发生物理异常")
    loads, area, air = [
        torch.stack(x).cpu().numpy() for x in (records, areas, airborne)
    ]
    points = torch.stack(positions).cpu().numpy()
    directions = axis.cpu().numpy()
    rows = []
    for i, T in enumerate(ended.tolist()):
        weight = float(p.fields["body_mass"][i, p.box]) * 9.81
        values = summarize(
            loads[:T, i],
            area[:T, i],
            air[:T, i],
            bool(carried[i] and not hit[i]),
            weight,
        )
        load = loads[:T, i].astype(float)
        dual = (load[:, 0, 0] + load[:, 2, 0] > 2e-5) & (
            load[:, 1, 0] + load[:, 3, 0] > 2e-5
        )
        segments = np.r_[False, air[:T, i] & dual, False]
        best = 0.0
        for left, right in np.flatnonzero(segments[1:] != segments[:-1]).reshape(-1, 2):
            cumulative = load[left:right].cumsum(0)
            supported = cumulative[:, :5, 1].sum(1) >= 0.8 * weight * 0.02 * np.arange(
                1, right - left + 1
            )
            supported &= cumulative[:, :5, 0].sum(1) >= 0.9 * cumulative[:, :8, 0].sum(
                1
            )
            net = (points[left:right, i] - points[left, i]) @ directions[i]
            best = max(best, float(net[supported].max(initial=0)))
        rows.append(
            dict(
                case=i,
                group=int(group[i]),
                weight_N=weight,
                size_m=cases[0][i].tolist(),
                initial_wxyz=initial_orientation[i].tolist(),
                goal_rotation=cases[4][i].tolist(),
                friction=float(p.fields["geom_friction"][i, p.geom, 0]),
                ground_friction=float(p.fields["geom_friction"][i, p.floor, 0])
                if ground_friction is not None
                else None,
                friction_components=p.fields["geom_friction"][i, p.geom].tolist(),
                slew_scale=float(p.rates[i, 0] / p.nominal_rates[0]),
                com_offset_m=p.fields["body_ipos"][i, p.box].tolist()
                if com_shift
                else [0.0, 0.0, 0.0],
                took_off=bool(took_off[i]),
                pedestal_m=float(env.pedestal_height[i]),
                peak_bottom_clearance_m=float(max_clearance[i]),
                best_airborne_alignment_m=float(best_air_error[i])
                if took_off[i]
                else None,
                longest_airborne_alignment_s=float(best_hold[i]) * 0.02,
                final_alignment_m=float(final_error[i]),
                chassis=bool(hit[i]),
                drop=bool(dropped[i]),
                tipped=bool(tip[i]),
                air_progress_m=float(max_air[i]),
                armor_progress_m=best,
                armor_transport=bool(
                    best >= 0.5 and not (hit[i] or tip[i] or values["endpoint_loaded"])
                ),
                **values,
            )
        )
    out.mkdir(parents=True, exist_ok=True)

    def stats(group_rows):
        return {
            k: sum(r[k] for r in group_rows)
            for k in (
                "armor_carry",
                "armor_transport",
                "took_off",
                "endpoint_loaded",
                "chassis",
                "drop",
                "tipped",
            )
        } | {"n": len(group_rows)}

    result = dict(
        kind=kind,
        checkpoint=str(checkpoint),
        skip=skip,
        pedestal=pedestal,
        pedestal_clearance_m=pedestal_clearance,
        com_shift=com_shift,
        tilt_degrees=tilt_degrees,
        ground_friction=ground_friction,
        armor_motion_damping=cfg.get("armor_motion_damping"),
        summary=stats(rows),
        groups={
            label: stats([r for r in rows if r["group"] == i])
            for i, label in enumerate(labels)
        },
        cases=rows,
    )
    (out / f"{kind}.json").write_text(json.dumps(result, indent=2))
    if video:
        trace = dict(
            kind=kind,
            size=cases[0].cpu().numpy(),
            start=cases[1].cpu().numpy(),
            goal=cases[3].cpu().numpy(),
            rotation=cases[4].cpu().numpy(),
            qpos=torch.stack(frames).cpu().numpy(),
            seconds=ended.cpu().numpy() * 0.02,
            armor_impulse_Ns=loads,
        )
        if pedestal:
            trace["pedestal"] = env.pedestal_height.cpu().numpy()
        for label, metric in (
            ("carry", "armor_carry"),
            ("transport", "armor_transport"),
        ):
            examples = [r for r in rows if r[metric]]
            if examples:
                example = max(
                    examples,
                    key=lambda row: (
                        (
                            row["group"] in (1, 2, 4)
                            if tilt_degrees is None
                            else tilt_degrees[row["group"]]
                        ),
                        row["group"] != 0,
                        row["armor_progress_m"],
                    ),
                )
                render(
                    trace,
                    out / f"{kind}-{label}-{example['case']}.mp4",
                    selected=example["case"],
                )
                break
    print(kind, result["summary"], result["groups"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--kind", choices=KINDS, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--count", type=int, default=160)
    p.add_argument("--skip", type=int, default=49856)
    p.add_argument("--adaptive", action="store_true")
    p.add_argument("--video", action="store_true")
    p.add_argument("--recovery", action="store_true")
    p.add_argument(
        "--pedestal", action="store_true", help="从独立随机高度的刚体取物台起抱"
    )
    p.add_argument(
        "--pedestal-clearance",
        type=float,
        nargs=2,
        metavar=("MIN", "MAX"),
        help="相对台面的目标箱底净空范围，单位 m",
    )
    p.add_argument("--com-shift", type=float, help="随机质心偏移的各轴最大比例")
    p.add_argument(
        "--tilt-degrees",
        type=float,
        nargs="+",
        help="从直立起抱，按给定角度分组评估目标倾斜",
    )
    p.add_argument("--ground-friction", type=float, nargs=2, metavar=("MIN", "MAX"))
    a = p.parse_args()
    evaluate(
        a.checkpoint,
        a.kind,
        a.out,
        a.count,
        a.skip,
        a.adaptive,
        a.video,
        a.recovery,
        a.pedestal,
        a.pedestal_clearance,
        a.com_shift,
        a.tilt_degrees,
        a.ground_friction,
    )
