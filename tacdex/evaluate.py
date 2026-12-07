"""固定留出场景评估与三类动作的同屏物理回放。"""

import argparse
import copy
import json
import math
import os
from pathlib import Path
import subprocess

import numpy as np

from .crate import hull
import torch
import wandb
from rsl_rl.algorithms import PPO

from .armor import GROUPS, summarize, surface_groups
from .deployment import load_policy
from .cloud import box_rotation
from . import source_revision
from .env import BoxEnv
from .model import NOMINAL, build_model, PEDESTAL_HALF_HEIGHT
from .train import tracking

LABELS = ("Lift", "Carry", "Rotate")


def fixed_cases(env):
    """构造 24 个固定场景，各 8 个抬箱、搬运或空中旋转目标。"""
    dev = env.device
    i = torch.arange(24, device=dev)
    j = i.remainder(8)
    group = i // 8
    size = i.new_tensor(NOMINAL, dtype=torch.float32) * torch.stack(
        [(0.9 + 0.2 * ((j * k + group) % 8) / 7) for k in (1, 3, 5)], 1
    )
    phi = j * (math.pi / 4) - math.pi / 2
    r = torch.where(group == 0, 0.99, 1.28 + 0.035 * j)
    pos = torch.stack((r * phi.cos(), r * phi.sin(), size[:, 2] / 2 + 0.0001), 1)
    yaw = 0.37 * j
    goal = pos.clone()
    angle = phi + 0.7
    travel = torch.where(
        group == 1, 0.85 + 0.03 * j, torch.where(group == 2, 0.24, 0.08)
    )
    goal[:, 0] += angle.cos() * travel
    goal[:, 1] += angle.sin() * travel
    roll = torch.where(
        group == 2, (0.65 + 0.08 * j) * torch.where(j % 2 == 0, 1.0, -1.0), 0.0
    )
    pitch = torch.where(group == 2, 0.3 + 0.08 * j, 0.0)
    rot = box_rotation(roll, pitch, yaw + torch.where(group == 2, 1.1, 0.06))
    goal[:, 2] = (rot[:, 2].abs() * size / 2).sum(1) + torch.where(
        group == 0, 0.15 + 0.01 * j, 0.18
    )
    return size, pos, yaw, goal, rot


def unseen_cases(env, skip=0):
    """固定低差异留出集，连续改变尺寸、出发方位、位移及目标朝向。"""
    # 单个、冻结的采样表。不同模型使用完全相同的位姿；每类三十二项。
    sequence = torch.quasirandom.SobolEngine(12, scramble=True, seed=42)
    if skip:
        sequence.fast_forward(skip)
    u = sequence.draw(96).to(env.device)
    row = torch.arange(len(u), device=env.device)
    task = row // 32
    size = u.new_tensor(NOMINAL) * (0.9 + 0.2 * u[:, :3])
    phi = 2 * math.pi * u[:, 3]
    rad = 0.98 + 0.62 * u[:, 4]
    pos = torch.stack((phi.cos() * rad, phi.sin() * rad, size[:, 2] / 2 + 0.0001), 1)
    yaw = math.pi * (2 * u[:, 5] - 1)
    direction = math.pi * 2 * u[:, 6]
    distance = torch.where(
        task == 1,
        0.7 + 0.40 * u[:, 7],
        torch.where(task == 2, 0.18 + 0.24 * u[:, 7], 0.06 + 0.08 * u[:, 7]),
    )
    goal = pos.clone()
    goal[:, 0] += distance * direction.cos()
    goal[:, 1] += distance * direction.sin()
    r = (2 * u[:, 8] - 1) * torch.where(task == 2, 1.4, 0.0)
    p = (2 * u[:, 9] - 1) * torch.where(task == 2, 0.95, 0.0)
    rot = box_rotation(
        r, p, yaw + (2 * u[:, 10] - 1) * torch.where(task == 2, math.pi, math.pi / 3)
    )
    goal[:, 2] = (rot[:, 2].abs() * size / 2).sum(1) + 0.10 + 0.24 * u[:, 11]
    return size, pos, yaw, goal, rot


def render(trace, output, selected=None):
    """将真实物理轨迹与半透明目标箱体渲染为 MP4。"""
    import mujoco
    from PIL import Image, ImageDraw

    kind = trace.get("kind", "box")
    m, _ = build_model(kind=kind, pedestal="pedestal" in trace)
    g = m.geom("carton").id
    crate_vertices = hull()[0] if kind == "beveled_crate" else None
    group = len(trace["size"]) // 3
    rows = [0, group, 2 * group] if selected is None else [selected]
    width, height = 432, 336
    closeup = selected is not None and "armor_impulse_Ns" in trace
    groups = surface_groups(m) if closeup else None
    azimuth = 38.0
    if selected is not None and "start" in trace:
        # 从运动方向的侧面观察，使起点的箱子和绿色目标在画面中分开。
        travel = trace["goal"][selected, :2] - trace["start"][selected, :2]
        normal = np.array([-travel[1], travel[0]])
        robot = trace["qpos"][-1, selected, :2] - trace["goal"][selected, :2]
        if np.dot(normal, robot) < 0:
            normal *= -1
        if np.linalg.norm(normal) > 1e-6:
            azimuth = float(np.degrees(np.arctan2(normal[1], normal[0])))
    renderer = mujoco.Renderer(m, height=height, width=width)
    data = mujoco.MjData(m)
    with subprocess.Popen(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{(len(rows) + int(closeup)) * width}x{height}",
            "-r",
            "12.5",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output),
        ],
        stdin=subprocess.PIPE,
    ) as pipe:
        for t, states in enumerate(trace["qpos"]):
            images = []
            if selected is not None and t * 0.08 > trace["seconds"][selected] + 0.08:
                break
            for k in rows:
                name = "Carry" if "kind" in trace else LABELS[k // group]
                half = trace["size"][k] / 2
                if "pedestal" in trace:
                    data.mocap_pos[0, :2] = trace["start"][k, :2]
                    data.mocap_pos[0, 2] = trace["pedestal"][k] - PEDESTAL_HALF_HEIGHT
                if crate_vertices is None:
                    m.geom_size[g] = (
                        half
                        if kind == "box"
                        else (
                            [half[0], half[2], 0]
                            if kind == "cylinder"
                            else [half[0], 0, 0]
                        )
                    )
                    m.geom_rbound[g] = np.linalg.norm(m.geom_size[g])
                data.qpos[:] = states[k]
                mujoco.mj_forward(m, data)
                cam = mujoco.MjvCamera()
                cam.lookat[:] = [
                    (states[k, 0] + trace["goal"][k, 0]) / 2,
                    (states[k, 1] + trace["goal"][k, 1]) / 2,
                    0.75,
                ]
                cam.azimuth = azimuth
                cam.elevation = -22
                cam.distance = 3.9
                renderer.update_scene(data, camera=cam)
                scene = renderer.scene
                ghost = scene.geoms[scene.ngeom]
                desired_rot = trace["rotation"][k].astype(float)
                desired_pos = trace["goal"][k].astype(float)
                if crate_vertices is not None:
                    goal_mesh = next(
                        node
                        for node in scene.geoms[: scene.ngeom]
                        if node.objtype == mujoco.mjtObj.mjOBJ_GEOM and node.objid == g
                    )
                    mesh_basis = np.empty(9)
                    mujoco.mju_quat2Mat(mesh_basis, m.geom_quat[g])
                    desired_pos = desired_pos + desired_rot @ m.geom_pos[g]
                    desired_rot = desired_rot @ mesh_basis.reshape(3, 3)
                mujoco.mjv_initGeom(
                    ghost,
                    m.geom_type[g],
                    m.geom_size[g],
                    desired_pos,
                    desired_rot.flatten(),
                    np.array([0.25, 0.95, 0.42, 0.23], dtype=np.float32),
                )
                if crate_vertices is not None:
                    ghost.dataid = goal_mesh.dataid
                scene.ngeom += 1
                image = Image.fromarray(renderer.render())
                box_rot = data.body("box").xmat.reshape(3, 3)
                extent = abs(box_rot[2]) @ half
                if kind == "cylinder":
                    extent = half[0] * np.linalg.norm(box_rot[2, :2]) + half[2] * abs(
                        box_rot[2, 2]
                    )
                elif kind == "sphere":
                    extent = half[0]
                if crate_vertices is not None:
                    extent = (crate_vertices @ box_rot[2]).max()
                clearance = states[k, -5] - extent
                ImageDraw.Draw(image).text(
                    (8, 8),
                    f"{name} #{k}   {min(t * 0.08 + 0.02, trace['seconds'][k]):.1f} s   clearance {100 * clearance:.1f} cm   goal in green",
                    fill=(255, 255, 255),
                    stroke_width=1,
                    stroke_fill=(20, 20, 20),
                )
                images.append(np.asarray(image))
                if closeup:
                    last = round(trace["seconds"][k] * 50) - 1
                    normal = trace["armor_impulse_Ns"][min(t * 4, last), k, :, 0] / 0.02
                    cam.lookat[:] = data.body("box").xpos
                    cam.elevation = -10
                    cam.azimuth += 60
                    cam.distance = 1.9
                    renderer.update_scene(data, camera=cam)
                    for geom in renderer.scene.geoms[: renderer.scene.ngeom]:
                        if geom.objtype == mujoco.mjtObj.mjOBJ_GEOM:
                            group_id = groups[geom.objid]
                            if group_id < 5 and normal[group_id] > 0.001:
                                geom.rgba[:] = [0.98, 0.48, 0.06, 1]
                    zoom = Image.fromarray(renderer.render())
                    draw = ImageDraw.Draw(zoom)
                    for line, label in enumerate(
                        (
                            "Amber: loaded armor group",
                            f"Left / right arm armor: {normal[0] + normal[2]:.1f} / {normal[1] + normal[3]:.1f} N",
                            f"Wrist ends: {normal[5]:.2f} N",
                        )
                    ):
                        draw.text(
                            (8, 8 + 17 * line),
                            label,
                            fill="white",
                            stroke_width=1,
                            stroke_fill="black",
                        )
                    images.append(np.asarray(zoom))
            pipe.stdin.write(np.concatenate(images, axis=1).tobytes())
        pipe.stdin.close()
        if pipe.wait() != 0:
            raise RuntimeError("ffmpeg 生成回放失败")
    renderer.close()


def evaluate(
    checkpoint, out, video=True, split="fixed", reference_only=False, armor_profile=None
):
    """在固定场景闭环运行策略，按回合统计成功、支撑来源和掉箱。

    Args:
        checkpoint: 可信训练检查点或与权重绑定的部署 JSON。
        out: 写入逐例数据、50 Hz 轨迹和视频的目录。
        video: 是否渲染留出任务回放。
        split: fixed、unseen 或 verification 场景集。
        reference_only: 是否评估配置中提供的示教参考。
        armor_profile: 可选的六维或十五维臂甲几何配置，用于同权重对照。
    """
    out.mkdir(exist_ok=True, parents=True)
    state = load_policy(checkpoint)
    if armor_profile is None:
        armor_profile = state["config"]["env"].get("armor_profile")
    n = 24 if split == "fixed" else 96
    env = BoxEnv(
        n,
        seed=42,
        auto_reset=False,
        geometry=state["config"]["env"].get("geometry", False),
        alignment_reward=state["config"]["env"].get("alignment_reward", False),
        monitor_contacts=True,
        armor_profile=armor_profile,
        armor_motion_damping=state["config"]["env"].get("armor_motion_damping"),
        primitives=state["config"]["env"].get("primitives", False),
        adaptive=state["config"]["env"].get("adaptive", False),
        grasp_profile=state["config"]["env"].get("grasp_profile"),
    )
    cases = (
        fixed_cases(env)
        if split == "fixed"
        else unseen_cases(env, skip=96 if split == "verification" else 0)
    )
    env.reset(env.ids, cases)
    if split == "verification":
        # 最终验证走上层接口，用实际提供的世界系点云恢复评价目标。
        env.set_target(env.target_world.clone())
    obs = env.get_observations()
    cfg = copy.deepcopy(state["config"]["ppo"])
    alg = PPO.construct_algorithm(obs, env, cfg, env.device)
    alg.load(
        state["algorithm"],
        load_cfg=dict(actor=True, critic=True, optimizer=False, iteration=False),
        strict=True,
    )
    alg.eval_mode()
    actor = alg.get_policy()
    if reference_only:
        if "reference" not in obs:
            raise ValueError("消融只适用于配置了几何反馈的策略")

        def actor(observation):
            return observation["reference"]

    done = torch.zeros(n, device=env.device, dtype=torch.bool)
    ended = torch.full((n,), env.max_episode_length, device=env.device)
    record = {}
    air_steps = torch.zeros_like(ended)
    grasp_steps = torch.zeros_like(ended)
    area_sum = torch.zeros(n, device=env.device)
    hits = torch.zeros_like(ended)
    contact_trace = torch.empty(env.max_episode_length, n, 2, device=env.device)
    armor_trace = torch.empty(
        env.max_episode_length, n, len(GROUPS), 2, device=env.device
    )
    armor_area = torch.empty_like(armor_trace[:, :, 0, 0])
    above = torch.empty_like(armor_area, dtype=torch.bool)
    box_xy = env.p.pos[:, env.p.box, :2]
    takeoff = box_xy.clone()
    travel_axis = torch.nn.functional.normalize(
        cases[3][:, :2] - cases[1][:, :2], dim=1
    )
    carried_to_goal = torch.zeros_like(done)
    air_previous = torch.zeros_like(done)
    airborne_hold = torch.zeros_like(ended)
    max_carry = torch.zeros_like(ended, dtype=torch.float32)
    # 接触只用于独立审计最终夹持，不向策略传递。
    import warp as wp

    contacts = env.p.d.contact
    pairs = wp.to_torch(contacts.geom)
    contact_rows = torch.arange(len(pairs), device=env.device)
    worldid = wp.to_torch(contacts.worldid)
    contact_dist = wp.to_torch(contacts.dist)
    nacon = wp.to_torch(env.p.d.nacon)
    names = [env.p.host.body(int(b)).name for b in env.p.host.geom_bodyid]
    side = torch.tensor(
        [1 if s.startswith("l_") else 2 if s.startswith("r_") else 0 for s in names],
        device=env.device,
    )
    both_steps = torch.zeros_like(ended)
    frames = []
    last_q = env.p.q.clone()
    poses = torch.empty(env.max_episode_length, n, 12, device=env.device)
    support = torch.empty(
        env.max_episode_length, n, 2, dtype=torch.bool, device=env.device
    )
    with torch.inference_mode():
        for step in range(env.max_episode_length):
            obs, _, terminal, extra = env.step(actor(obs))
            active = ~done
            if env.p.history_t.any() or not torch.isfinite(env.p.q).all():
                raise RuntimeError("评估物理溢出或状态异常")
            # 只累计同一段连续离地超过 5 cm 的水平净位移，落地即重置段起点。
            air = extra["metrics"]["height_m"] > 0.05
            armor_trace[step] = env.p.armor.tensor
            armor_area[step] = (
                extra["metrics"]["armor_area_cm2"]
                if "armor_area_cm2" in extra["metrics"]
                else env.p.grasp.coverage(env.p.armor.arm_roles)
            )
            above[step] = air
            area = extra["metrics"]["bilateral_area_cm2"]
            hit = extra["metrics"]["chassis_hit"].bool()
            contact_trace[step] = torch.stack((hit.float(), area), 1)
            air_steps += (active & air).long()
            grasp_steps += (active & air & (area > 0)).long()
            area_sum += active * air * area
            hits += (active & hit).long()
            takeoff = torch.where((air & ~air_previous)[:, None], box_xy, takeoff)
            distance = torch.where(air, (box_xy - takeoff).norm(dim=1), 0.0)
            max_carry = torch.maximum(max_carry, distance)
            progress = ((box_xy - takeoff) * travel_axis).sum(1)
            airborne_hold = torch.where(air & (env.streak > 0), airborne_hold + 1, 0)
            # 必须在同一次悬空搬运中向目的地方向移动并保持到位。
            carried_to_goal |= (
                active
                & air
                & (airborne_hold >= env.cfg["hold_steps"])
                & (progress >= 0.5)
                & ~env.tipped
            )
            air_previous = air
            world = worldid.long().clamp(0, n - 1)
            hit = (
                (contact_rows < nacon[0])
                & (pairs == env.p.geom).any(1)
                & (contact_dist <= 0.0005)
            )
            robot = (
                torch.where(pairs[:, 0] == env.p.geom, pairs[:, 1], pairs[:, 0])
                .long()
                .clamp(0, len(names) - 1)
            )
            left = torch.zeros_like(ended).scatter_add_(
                0, world, (hit & (side[robot] == 1)).long()
            )
            right = torch.zeros_like(ended).scatter_add_(
                0, world, (hit & (side[robot] == 2)).long()
            )
            poses[step] = torch.cat(
                (env.p.pos[:, env.p.box], env.p.rot[:, env.p.box].flatten(1)), 1
            )
            support[step] = torch.stack((left > 0, right > 0), 1)
            both_steps = torch.where(
                env.streak > 0, both_steps + ((left > 0) & (right > 0)).long(), 0
            )
            for key, arr in {
                "chassis_touched": hits > 0,
                "chassis_contact_steps": hits,
                "clear_carry": carried_to_goal & (hits == 0),
                "air_area_cm2": area_sum / air_steps.clamp_min(1),
                "grasp_area_cm2": area_sum / grasp_steps.clamp_min(1),
                "air_steps": air_steps,
                "air_grasp_steps": grasp_steps,
                "airborne_travel_m": max_carry,
                "carried_to_goal": carried_to_goal,
                "signed_airborne_progress_m": torch.where(air, progress, 0.0),
                "bilateral_steps_in_hold": both_steps,
                **extra["metrics"],
                **{
                    k: getattr(env, k)
                    for k in (
                        "reached",
                        "held",
                        "tipped",
                        "dropped",
                        "max_height",
                        "max_travel",
                    )
                },
            }.items():
                if key not in record:
                    record[key] = torch.zeros_like(arr)
                record[key] = torch.where(active, arr, record[key])
            last_q[active] = env.p.q[active]
            if step % 4 == 0:
                frames.append(last_q.cpu().numpy().copy())
            ended[active & terminal] = step + 1
            done |= terminal
            if done.all():
                break
    loads, areas, airborne = [
        t[: step + 1].cpu().numpy() for t in (armor_trace, armor_area, above)
    ]
    weights = (
        (env.p.fields["body_mass"][:, env.p.box] * abs(env.p.host.opt.gravity[2]))
        .cpu()
        .numpy()
    )
    rows = []
    for i in range(n):
        row = {k: v[i].item() for k, v in record.items()}
        active_steps = int(ended[i])
        row.update(
            summarize(
                loads[:active_steps, i],
                areas[:active_steps, i],
                airborne[:active_steps, i],
                row["clear_carry"],
                weights[i],
            )
        )
        rows.append(
            dict(
                case=i,
                task=LABELS[i // (n // 3)],
                seconds=0.02 * ended[i].item(),
                **row,
            )
        )
    summary = {}
    for label in (*LABELS, "all"):
        items = [r for r in rows if label == "all" or r["task"] == label]
        summary[label] = {
            k: float(np.mean([r[k] for r in items]))
            for k in (
                "reached",
                "held",
                "tipped",
                "dropped",
                "max_height",
                "max_travel",
                "error_m",
                "log_error",
                "clear_carry",
                "armor_carry",
                "endpoint_loaded",
                "armor_bilateral_fraction",
                "armor_normal_share",
                "armor_vertical_weight_fraction",
                "armor_area_cm2",
                "chassis_touched",
                "air_area_cm2",
                "grasp_area_cm2",
                "airborne_travel_m",
                "carried_to_goal",
            )
        }
        summary[label]["count"] = len(items)
    payload = dict(
        checkpoint=str(checkpoint),
        trained_updates=state["iteration"],
        split=split,
        policy="reference_only" if reference_only else "checkpoint",
        evaluation_git=source_revision(),
        armor_profile=armor_profile,
        geometry=state["config"]["env"].get("geometry", False),
        summary=summary,
        cases=rows,
    )
    (out / "evaluation.json").write_text(json.dumps(payload, indent=2))
    trace = dict(
        armor_impulse_Ns=loads,
        armor_area_cm2=areas,
        load_groups=np.asarray(GROUPS),
        box_weight_N=weights,
        qpos=np.stack(frames),
        seconds=ended.cpu().numpy() * 0.02,
        size=cases[0].cpu().numpy(),
        goal=cases[3].cpu().numpy(),
        rotation=cases[4].cpu().numpy(),
        scoring_points=env.template.cpu().numpy(),
        start=cases[1].cpu().numpy(),
        scoring_goal=env.score_world.cpu().numpy(),
        chassis_hit_50hz=contact_trace[: step + 1, :, 0].cpu().numpy().astype(bool),
        bilateral_area_cm2_50hz=contact_trace[: step + 1, :, 1].cpu().numpy(),
        box_pose_50hz=poses[: step + 1].cpu().numpy(),
        arm_contact_50hz=support[: step + 1].cpu().numpy(),
    )
    np.savez_compressed(out / "replay.npz", **trace)
    if video:
        render(trace, out / "replay.mp4")
        criterion = (
            "armor_carry" if env.cfg["armor_profile"] is not None else "clear_carry"
        )
        first = next(
            (r["case"] for r in rows if r["task"] == "Carry" and r[criterion]),
            None,
        )
        if first is not None:
            render(trace, out / f"carry_case_{first}.mp4", selected=first)
    log = tracking(
        out,
        dict(training=state["config"], updates=state["iteration"], split="held_out"),
    )
    values = {
        f"{label}/{k}": v
        for label, metrics in summary.items()
        for k, v in metrics.items()
    }
    if video:
        values["replay"] = wandb.Video(str(out / "replay.mp4"), format="mp4")
    log.log(values)
    log.finish()
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    os.environ.setdefault("MUJOCO_GL", "egl")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument(
        "--split", choices=["fixed", "unseen", "verification"], default="fixed"
    )
    parser.add_argument("--reference-only", action="store_true")
    parser.add_argument(
        "--armor-profile",
        type=float,
        nargs="+",
        help="用冻结的前臂甲参数评估微调前的控制器",
    )
    a = parser.parse_args()
    evaluate(
        a.checkpoint, a.out, not a.no_video, a.split, a.reference_only, a.armor_profile
    )
