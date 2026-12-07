"""单课程、无触觉的 RML63 箱体位姿跟踪环境。"""

import math

import numpy as np
import torch
from tensordict import TensorDict

from .cloud import (
    box_rotation,
    errors,
    encode_pair,
    recover_box,
    score_template,
    transform,
)
from .objects import (
    dimensions,
    sample_surface,
    support_height,
    symmetric_score,
    quaternion,
    recover_round,
    ROUND_KINDS,
    crate_scoring_points,
    resting_sphere_orientation,
)
from .model import action_targets
from .physics import Physics


class BoxEnv:
    """并行环境，策略动作顺序为左六轴、右六轴、前向速度、偏航角速度。"""

    num_actions = 14
    max_episode_length = 1000

    def __init__(
        self,
        num_envs,
        seed=42,
        auto_reset=True,
        device="cuda:0",
        geometry=False,
        alignment_reward=False,
        grasp_reward=False,
        grasp_profile=None,
        monitor_contacts=False,
        armor_profile=None,
        kind="box",
        randomize=False,
        primitives=False,
        adaptive=False,
        recovery=False,
        carry_reward=False,
        pedestal=False,
        com_shift=0.0,
        transport_domain=False,
        ground_friction=None,
        armor_motion_damping=None,
    ):
        if not 0 <= com_shift <= 0.25:
            raise ValueError("质心偏移比例应为 0–0.25，以物体外尺寸为基准")
        if ground_friction is not None and (
            len(ground_friction) != 2
            or not 0 < ground_friction[0] <= ground_friction[1] <= 3
        ):
            raise ValueError("地面摩擦需给出 0–3 内的正数下限和上限")
        if armor_motion_damping is not None and geometry != "cartesian":
            raise ValueError("点云阻尼需要笛卡尔盔甲控制器")
        self.device, self.num_envs, self.auto_reset = device, num_envs, auto_reset
        self.cfg = dict(
            seed=seed,
            dt=0.002,
            decimation=10,
            d0=0.02,
            points=128,
            size_range=[0.9, 1.1],
            threshold=0.02,
            hold_steps=25,
        )
        self.cfg["alignment_reward"] = alignment_reward
        self.memory = None
        if geometry == "memory":
            from .geometry import GraspMemory

            self.memory = GraspMemory(num_envs, device)
        self.terminate_on_success = True
        self.geometry = geometry
        self.cfg["geometry"] = geometry
        self.rng = torch.Generator(device=device).manual_seed(seed)
        self.cfg["grasp_reward"] = grasp_reward
        self.cfg["com_shift"] = com_shift
        self.cfg["ground_friction"] = ground_friction
        self.ground_rng = (
            torch.Generator(device=device).manual_seed(seed ^ 0x0B95)
            if ground_friction is not None
            else None
        )
        self.mass_rng = (
            torch.Generator(device=device).manual_seed(seed) if com_shift else None
        )
        self.cfg["grasp_profile"] = grasp_profile
        self.cfg["armor_profile"] = armor_profile
        self.cfg["armor_motion_damping"] = armor_motion_damping
        self.kind = kind
        self.cfg.update(
            kind=kind,
            randomize=randomize,
            primitives=primitives or kind != "box",
            adaptive=adaptive,
            recovery=recovery,
            carry_reward=carry_reward,
            transport_domain=transport_domain,
        )
        self.p = Physics(
            num_envs,
            device,
            monitor_contacts=monitor_contacts or grasp_reward,
            kind=kind,
            randomize=randomize,
            pedestal=pedestal,
            offset_mass=bool(com_shift),
            ground_randomize=ground_friction is not None,
        )
        self.pedestal_height = torch.zeros(num_envs, device=device)
        self.chassis_touched = torch.zeros(num_envs, device=device, dtype=torch.bool)
        self.endpoint_touched = torch.zeros_like(self.chassis_touched)
        self.armor_lifted = torch.zeros_like(self.chassis_touched)
        self.ids = torch.arange(num_envs, device=device)

        def zeros(*shape, dtype=torch.float):
            return torch.zeros(num_envs, *shape, device=device, dtype=dtype)

        self.size, self.goal, self.goal_rot = zeros(3), zeros(3), zeros(3, 3)
        self.template, self.target_world, self.score_world = (
            zeros(128, 3) for _ in range(3)
        )
        self.episode_length_buf, self.streak = (
            zeros(dtype=torch.long) for _ in range(2)
        )
        self.reached, self.held, self.lifted, self.dropped, self.tipped = (
            zeros(dtype=torch.bool) for _ in range(5)
        )
        self.max_height, self.max_travel, self.prev_error, self.prev_approach = (
            zeros() for _ in range(4)
        )
        if alignment_reward:
            self.box_start = zeros(3)
            self.box_start_rot = zeros(3, 3)
            self.moved = zeros(dtype=torch.bool)
        if carry_reward:
            self.suspended = zeros(dtype=torch.bool)
            self.takeoff_point = zeros(2)
            self.carry_hold = zeros(dtype=torch.long)
            self.carry_goal = zeros(dtype=torch.bool)
            self.transport_awarded = zeros(dtype=torch.bool)
        self.previous = zeros(14)
        self.arm_bodies = [
            self.p.host.body(f"{s}_link{i}").id for s in ("l", "r") for i in (4, 6)
        ]
        self.ready = zeros(12).new_tensor(
            [-0.55, -1.3, -1.0, 0.0, 0.0, 0.0, 0.55, -1.3, -1.0, 0.0, 0.0, 0.0]
        )
        self.feedback = None
        self.cached = None
        if geometry == "feedback":
            from .feedback import ObservedFeedback

            self.feedback = ObservedFeedback(
                num_envs, device, self.p.host, self.ready, self.p.limits
            )
        if geometry == "cartesian":
            from .cartesian import CartesianObservation

            self.feedback = CartesianObservation(
                num_envs, device, self.p.host, self.ready, self.p.limits
            )
            self.feedback.use_grasp_profile(grasp_profile)
            self.feedback.use_armor(armor_profile)
            self.feedback.use_armor_motion_damping(armor_motion_damping)
        if self.feedback is not None:
            self.feedback.primitives = self.cfg["primitives"]
            self.feedback.adaptive = adaptive
            self.feedback.recovery = recovery
        self.reset(self.ids)

    @torch.inference_mode()
    def reset(self, ids, cases=None):
        """重置指定世界，可提供固定评估场景。

        Args:
            ids: 要重置的并行世界行号。
            cases: 外尺寸和起点 [B,3]（m）、偏航 [B]（rad）或 wxyz [B,4]、
                目标位置 [B,3]（m）、目标旋转矩阵 [B,3,3]。第六项可提供
                每例取物台面高度 [B]（m），需要启用刚体取物台。
        """
        if self.feedback is not None:
            self.feedback.reset(ids)
        if self.memory is not None:
            self.memory.reset(ids)
        if self.cfg["carry_reward"]:
            self.suspended[ids] = self.carry_goal[ids] = False
            self.takeoff_point[ids] = 0
            self.carry_hold[ids] = 0
            self.transport_awarded[ids] = False
        self.chassis_touched[ids] = False
        self.endpoint_touched[ids] = False
        self.armor_lifted[ids] = False
        p, n = self.p, len(ids)
        u = torch.rand(n, 12, generator=self.rng, device=self.device)
        size = dimensions(self.kind, u[:, :3])
        phi, radius = u[:, 3] * 2 * math.pi, 0.98 + 0.62 * u[:, 4]
        pos = torch.stack(
            (phi.cos() * radius, phi.sin() * radius, size[:, 2] / 2 + 0.0001), dim=1
        )
        yaw = (2 * u[:, 5] - 1) * math.pi
        heading, travel = 2 * math.pi * u[:, 6], 0.12 + 0.98 * u[:, 7]
        goal = pos.clone()
        goal[:, 0] += heading.cos() * travel
        goal[:, 1] += heading.sin() * travel
        floor = u[:, 8] < 0.2
        pitch = torch.where(floor, 0.0, (2 * u[:, 9] - 1) * math.pi / 2)
        roll = torch.where(floor, 0.0, (2 * u[:, 10] - 1) * math.pi)
        rot = box_rotation(roll, pitch, yaw + (2 * u[:, 11] - 1) * math.pi)
        clearance = torch.where(floor, 0.0, 0.10 + 0.25 * (u[:, 8] - 0.2) / 0.8)
        roll0, pitch0 = yaw * 0, yaw * 0
        mass_scale, mu, slew = 1.0, None, 1.0
        if self.cfg["randomize"]:
            dr = torch.rand(n, 9, device=self.device, generator=self.rng)
            mass_scale = 0.65 + 0.8 * dr[:, 0]
            mu = torch.stack(
                (
                    0.55 + 0.70 * dr[:, 1],
                    0.002 + 0.008 * dr[:, 6],
                    0.00005 + 0.00030 * dr[:, 7],
                ),
                1,
            )
            slew = 0.85 + 0.30 * dr[:, 8:9]
            if self.cfg["adaptive"]:
                uangle = 2 * u[:, 9:12] - 1
                roll = torch.where(
                    floor,
                    0.0,
                    torch.where(
                        dr[:, 5] < 0.2,
                        0.5 * math.pi * torch.sign(uangle[:, 0]),
                        0.65 * uangle[:, 0] * (dr[:, 5] > 0.52),
                    ),
                )
                pitch = torch.where(floor, 0.0, 0.48 * uangle[:, 1] * (dr[:, 5] > 0.52))
                rot = box_rotation(roll, pitch, yaw + uangle[:, 2] * math.pi / 2)

            roll0 = torch.where(
                dr[:, 2] < 0.2,
                math.pi / 2,
                torch.where(dr[:, 2] < 0.55, (2 * dr[:, 3] - 1) * 0.52, 0.0),
            )
            pitch0 = torch.where(
                (dr[:, 2] >= 0.2) & (dr[:, 2] < 0.55), (2 * dr[:, 4] - 1) * 0.35, 0.0
            )
            pos[:, 2] = (
                support_height(self.kind, size, box_rotation(roll0, pitch0, yaw))
                + 0.0001
            )
        if self.cfg["transport_domain"]:
            # 固定的搬运任务分布覆盖全方位进场，目标位移 0.65–1.10 m。
            xy_direction = torch.stack((heading.cos(), heading.sin()), 1)
            goal[:, :2] = pos[:, :2] + xy_direction * (0.65 + 0.45 * u[:, 7:8])
            tilted = u[:, 9] < 0.34
            roll = torch.where(tilted, (2 * u[:, 10] - 1) * 0.52, 0.0)
            pitch = torch.where(tilted, (2 * u[:, 11] - 1) * 0.36, 0.0)
            extra = torch.rand(n, 2, device=self.device, generator=self.rng)
            rot = box_rotation(roll, pitch, yaw + (2 * extra[:, 0] - 1) * math.pi / 3)
            clearance = 0.14 + 0.14 * u[:, 8]
            gentle = extra[:, 1] < 0.20
            roll0 = torch.where(gentle, (2 * u[:, 6] - 1) * 0.28, 0.0)
            pitch0 = torch.where(gentle, (2 * u[:, 5] - 1) * 0.22, 0.0)
            pos[:, 2] = (
                support_height(self.kind, size, box_rotation(roll0, pitch0, yaw))
                + 0.0001
            )
        goal[:, 2] = support_height(self.kind, size, rot) + clearance
        pose = quaternion(roll0, pitch0, yaw)
        top = yaw * 0
        if cases is not None:
            size, pos, orientation, goal, rot = cases[:5]
            if len(cases) > 5:
                if self.p.pedestal_geom is None:
                    raise ValueError("台面高度需要启用取物台")
                top = cases[5]

            pose = (
                orientation
                if orientation.ndim == 2
                else quaternion(orientation * 0, orientation * 0, orientation)
            )
        p.reset(ids)
        displacement = None
        if self.mass_rng is not None:
            u_com = torch.rand(n, 3, device=self.device, generator=self.mass_rng)
            displacement = (2 * u_com - 1) * self.cfg["com_shift"] * size
        if (
            displacement is not None
            and self.kind == "sphere"
            and self.p.pedestal_geom is not None
        ):
            # 偏心球放上取物台时先处于重力平衡姿态，避免回合开始就被初始转矩推出台面。
            pose = torch.where(
                (top > 0)[:, None], resting_sphere_orientation(displacement), pose
            )
        p.resize(ids, size, mass_scale, mu, slew, displacement)
        if self.ground_rng is not None:
            low, high = self.cfg["ground_friction"]
            u_floor = torch.rand(n, device=self.device, generator=self.ground_rng)
            p.fields["geom_friction"][ids, p.floor, 0] = low + (high - low) * u_floor

        if self.p.pedestal_geom is not None:
            self.pedestal_height[ids] = top
            p.set_pedestal(
                ids,
                pos[:, :2] if cases is not None and len(cases) > 5 else pos[:, :2] + 10,
                top,
            )

        p.q[ids[:, None], p.arm_q] = self.ready
        p.ctrl[ids, 2:] = self.ready
        p.targets[ids] = self.ready
        p.q[ids, -7:-4] = pos
        p.q[ids, -4:] = pose
        p.refresh()
        if self.cfg["alignment_reward"]:
            self.box_start[ids] = p.pos[ids, p.box]
            self.box_start_rot[ids] = p.rot[ids, p.box]
            self.moved[ids] = False
        self.size[ids] = size
        if self.kind == "box":
            self.template[ids] = score_template(size, self.rng)
        elif self.kind == "beveled_crate":
            self.template[ids] = crate_scoring_points(size, self.rng)
        else:
            self.template[ids] = sample_surface(self.kind, size, generator=self.rng)
        self.episode_length_buf[ids] = 0
        for attr in (self.reached, self.held, self.lifted, self.dropped, self.tipped):
            attr[ids] = False
        self.max_height[ids], self.max_travel[ids] = 0.0, 0.0
        self.previous[ids] = 0.0
        target = transform(
            sample_surface(self.kind, size, generator=self.rng), goal, rot
        )
        self._set_goal(ids, target, goal, rot)

    def _set_goal(self, ids, points, origin, rotation):
        self.cached = None
        self.target_world[ids], self.goal[ids], self.goal_rot[ids] = (
            points,
            origin,
            rotation,
        )
        self.score_world[ids] = transform(self.template[ids], origin, rotation)
        _, self.prev_error[ids] = self._error(ids)
        self.prev_approach[ids] = self._approach(ids)
        self.streak[ids] = 0
        self.reached[ids], self.held[ids] = False, False

    @torch.inference_mode()
    def set_target(self, points_world, ids=None):
        """从世界系点云设置目标，立即更新策略输入与奖励基准。

        Args:
            points_world: 单一 [128, 3] 或按环境排列的 [B, 128, 3]，单位 m。
            ids: 要更新的世界索引，默认全部。单一目标只适用于相同尺寸的箱子。
        """
        ids = (
            self.ids
            if ids is None
            else torch.as_tensor(ids, device=self.device).reshape(-1)
        )
        pts = torch.as_tensor(
            points_world, dtype=torch.float32, device=self.device
        ).detach()
        if pts.ndim == 2:
            pts = pts.expand(len(ids), -1, -1)
        if pts.shape != (len(ids), 128, 3):
            raise ValueError("目标形状应为 [B,128,3]")
        if self.kind in ROUND_KINDS:
            origin, rot = recover_round(pts, self.size[ids], self.kind)
        else:
            fits = [
                recover_box(a, s)
                for a, s in zip(pts.cpu().numpy(), self.size[ids].cpu().numpy())
            ]
            origin, rot = [pts.new_tensor(np.stack(v)) for v in zip(*fits)]
        if self.geometry == "cartesian" and self.feedback.armor_gains is not None:
            changed = (self.target_world[ids] != pts).any(dim=(1, 2))
            self.feedback.new_target(ids[changed])
        self._set_goal(ids, pts, origin, rot)

    def _error(self, ids):
        p = self.p
        if self.kind in ROUND_KINDS:
            return symmetric_score(
                self.kind,
                self.template[ids],
                p.pos[ids, p.box],
                p.rot[ids, p.box],
                self.goal[ids],
                self.goal_rot[ids],
                self.cfg["d0"],
            )
        points = transform(self.template[ids], p.pos[ids, p.box], p.rot[ids, p.box])
        return errors(points, self.score_world[ids], self.cfg["d0"])

    def _forearm_pads(self, ids):
        """从 link4 的世界位姿取双侧臂甲控制点 [B,2,3]，单位 m。"""
        p = self.p
        bodies = self.arm_bodies[::2]
        rot = p.rot[ids][:, bodies]
        depth = self.feedback.armor_profile[ids, 0, None, None]
        radial = (0.077 - 0.26 * depth).clamp(0.006, 0.066)
        return (
            p.pos[ids][:, bodies] - depth * rot[:, :, :, 2] - radial * rot[:, :, :, 1]
        )

    def _approach(self, ids):
        p = self.p
        armor = self.cfg["armor_profile"] is not None
        arms = self._forearm_pads(ids) if armor else p.pos[ids][:, self.arm_bodies]
        local = (arms - p.pos[ids, p.box, None]) @ p.rot[ids, p.box]
        dist = (local.abs() - self.size[ids, None] / 2).clamp_min(0).norm(dim=2)
        return dist.mean(1) if armor else dist.reshape(-1, 2, 2).amin(2).mean(1)

    def grasp_distance(self):
        """计算策略使用的双侧前臂甲或腕端到箱体相对两侧的平均距离（m），只用于训练奖励。"""
        p = self.p
        rotation = p.rot[:, p.box]
        # 左腕应在底盘 +X 侧，可从箱体四个水平方向接近。
        axis_dot = (rotation[:, :, :2] * p.rot[:, p.base, :, :1]).sum(1)
        idx = axis_dot.abs().argmax(1)
        axis = rotation[self.ids, :, idx] * axis_dot[self.ids, idx].sign()[:, None]
        half = 0.5 * self.size[self.ids, idx]
        center = p.pos[:, p.box] + 0.25 * self.size[:, 2:3] * rotation[:, :, 2]
        offset = axis * half[:, None]
        handles = torch.stack((center + offset, center - offset), 1)
        pads = (
            self._forearm_pads(self.ids)
            if self.cfg["armor_profile"] is not None
            else p.pos[:, self.arm_bodies[1::2]]
        )
        return (pads - handles).norm(dim=2).mean(1)

    def get_observations(self):
        """取得两组独立箱面点及本体状态，以底盘的位置和偏航为共同参考。"""
        p = self.p
        if self.cached is not None:
            return self.cached
        pos, rot = p.pos[:, p.base], p.rot[:, p.base]
        yaw = torch.atan2(rot[:, 1, 0], rot[:, 0, 0])
        frame = box_rotation(yaw * 0, yaw * 0, yaw)
        current = transform(
            sample_surface(self.kind, self.size, generator=self.rng),
            p.pos[:, p.box],
            p.rot[:, p.box],
        )
        a = (current - pos[:, None]) @ frame
        b = (self.target_world - pos[:, None]) @ frame
        clouds = encode_pair(a, b, self.cfg["d0"])
        lin = torch.bmm(p.v[:, None, :3], frame).squeeze(1)
        proprio = torch.cat(
            (
                p.q[:, p.arm_q],
                p.v[:, p.arm_v],
                lin,
                p.v[:, 3:6],
                rot[:, 2],
                self.previous,
            ),
            1,
        )
        if self.geometry == "cartesian":
            shape, context, kinematics = self.feedback.observe(clouds, proprio)
            self.cached = TensorDict(
                dict(
                    cloud=clouds,
                    geometry=shape,
                    context=context,
                    kinematics=kinematics,
                    proprio=proprio,
                ),
                batch_size=[self.num_envs],
            )
            if self.feedback.adjust is not None:
                self.cached["grasp_adjust"] = self.feedback.adjust
            if self.feedback.armor_profile is not None:
                self.cached["armor_profile"] = self.feedback.armor_profile
            if self.feedback.arm_geometry is not None:
                self.cached["armor_geometry"] = self.feedback.arm_geometry
            if self.feedback.armor_trim is not None:
                self.cached["armor_trim"] = self.feedback.armor_trim
            return self.cached
        if self.feedback is not None:
            features, reference = self.feedback.observe(clouds, proprio)
            self.cached = TensorDict(
                dict(
                    cloud=clouds,
                    geometry=features,
                    proprio=proprio,
                    reference=reference,
                ),
                batch_size=[self.num_envs],
            )
            return self.cached
        if self.geometry:
            from .geometry import box_features

            features = box_features(clouds)
            if self.memory is not None:
                features = self.memory.observe(features, self.episode_length_buf)
            return TensorDict(
                dict(cloud=clouds, geometry=features, proprio=proprio),
                batch_size=[self.num_envs],
            )
        return TensorDict(
            dict(cloud=clouds, proprio=proprio), batch_size=[self.num_envs]
        )

    def step(self, actions):
        """执行一拍并返回观测、奖励、结束标记与本回合指标。"""
        p = self.p
        a = actions.clamp(-1, 1)
        if self.cfg["grasp_profile"] is not None:
            from .cartesian import protect_chassis

            a = protect_chassis(a, self.get_observations()["grasp_adjust"])
        # 零动作对应舒展的待机姿态，两侧量程覆盖完整绝对关节范围。
        p.command(*action_targets(a, self.ready, p.limits))
        delta = (a - self.previous).square().mean(1)
        self.previous.copy_(a)
        p.advance()
        self.cached = None
        self.episode_length_buf += 1
        raw, err = self._error(self.ids)
        approach = self._approach(self.ids)
        arrived = raw < self.cfg["threshold"]
        self.streak = torch.where(arrived, self.streak + 1, 0)
        self.reached |= arrived
        stable = self.streak >= self.cfg["hold_steps"]
        new_hold = stable & ~self.held
        self.held |= stable
        height = p.pos[:, p.box, 2] - support_height(
            self.kind, self.size, p.rot[:, p.box]
        )
        travel = p.pos[:, p.base, :2].norm(dim=1)
        self.max_height = torch.maximum(self.max_height, height)
        self.max_travel = torch.maximum(self.max_travel, travel)
        self.lifted |= height > 0.05
        drop = self.lifted & (height < 0.012) & (p.v[:, -4] < -0.25)
        first_drop = drop & ~self.dropped
        self.dropped |= drop
        self.tipped |= p.rot[:, p.base, 2, 2] < math.cos(math.radians(48))
        grip_distance = self.grasp_distance()
        approach_progress = self.prev_approach - approach
        if self.cfg["alignment_reward"]:
            # 箱心平移 2 cm 或相对起始姿态转动 5°，即关闭接近辅助项。
            translated = (p.pos[:, p.box] - self.box_start).norm(dim=1) > 0.02
            trace = (p.rot[:, p.box] * self.box_start_rot).sum((1, 2))
            self.moved |= translated | (trace < 1 + 2 * math.cos(math.radians(5)))
            shaping = 0.05 * (~self.moved) * approach_progress
        else:
            close = torch.exp(-8 * grip_distance)
            lift = (height / 0.16).clamp(0, 1)
            # 远处有接近梯度，两腕包住箱体后主要奖励真实离地与目标跟踪。
            shaping = 0.08 * torch.exp(-2 * grip_distance) + 0.20 * close + close * lift
            shaping += (close + 2 * lift) * torch.exp(-1.8 * err)
            if self.geometry in ("feedback", "memory", "cartesian"):
                clearance = self.goal[:, 2] - support_height(
                    self.kind, self.size, self.goal_rot
                )
                support = torch.where(
                    clearance > 0.05,
                    (height / 0.07).clamp(0, 1),
                    torch.exp(-20 * height.clamp_min(0)),
                )
                shaping += 4 * support * torch.exp(-0.8 * err)

            shaping += 0.18 * approach_progress

        reward = (
            shaping
            + self.prev_error
            - err
            + 0.02 * arrived
            + new_hold.float()
            - 0.0002 * delta
            - 0.5 * self.tipped
        )
        contact_metrics = {}
        if p.grasp is not None:
            hit = p.grasp.hit_t.bool()
            first_hit = hit & ~self.chassis_touched
            self.chassis_touched |= hit
            area = p.grasp.coverage()
            contact_metrics = {"chassis_hit": hit.float(), "bilateral_area_cm2": area}
            if self.cfg["armor_profile"] is not None:
                loads = p.armor.tensor[:, :, 0]
                arm_area = p.grasp.coverage(p.armor.arm_roles)
                contact_metrics["armor_area_cm2"] = arm_area
                contact_metrics["wrist_end_N"] = loads[:, 5] / 0.02
                wrist = loads[:, 5] > 0
                first_wrist = wrist & ~self.endpoint_touched
                self.endpoint_touched |= wrist
                previously_lifted = (
                    self.armor_lifted.clone() if self.cfg["transport_domain"] else None
                )
                self.armor_lifted |= (
                    (arm_area > 0)
                    & (height > 0.05)
                    & ~self.endpoint_touched
                    & ~self.chassis_touched
                )
            if self.cfg["grasp_reward"]:
                # 只有当前左右臂确实受力时才有覆盖收益。趋近目标的箱子收益更高。
                coverage = (area / 32.0).clamp(0, 1)
                if self.cfg["armor_profile"] is not None:
                    coverage = (arm_area / 32.0).clamp(0, 1)
                    # 将几何成功奖励限定在干净抱持。腕端首次受力即作为失败记录。
                    invalid = (
                        self.endpoint_touched | self.chassis_touched | (arm_area <= 0)
                    )
                    reward -= (
                        invalid * (0.02 * arrived + new_hold.float())
                        + 2.0 * first_wrist
                    )
                    weight = p.fields["body_mass"][:, p.box] * abs(
                        p.host.opt.gravity[2]
                    )
                    vertical = p.armor.tensor[:, :5, 1].sum(1) / (0.02 * weight)
                    clean_support = (
                        (loads[:, 5] == 0) & (arm_area > 0) & ~self.chassis_touched
                    )
                    reward += (
                        0.025
                        * clean_support
                        * vertical.clamp(0, 1)
                        * (height / 0.05).clamp(0, 1)
                        * torch.exp(-err)
                    )
                    reward -= 0.08 * (loads[:, 5] > 0) + 0.015 * (
                        loads[:, 5] / (0.02 * weight)
                    ).clamp(0, 3)
                    coverage *= clean_support
                    if self.cfg["carry_reward"]:
                        airborne = (
                            (height > 0.05) & clean_support & ~self.endpoint_touched
                        )
                        box_xy = p.pos[:, p.box, :2]
                        self.takeoff_point = torch.where(
                            (airborne & ~self.suspended)[:, None],
                            box_xy,
                            self.takeoff_point,
                        )
                        self.suspended = airborne
                        want = self.goal[:, :2] - self.takeoff_point
                        toward = torch.nn.functional.normalize(want, dim=1)
                        progress = ((box_xy - self.takeoff_point) * toward).sum(1)
                        # 对符合接触约束的同一连续悬空段给予进度与对齐奖励。
                        self.carry_hold = torch.where(
                            airborne & arrived, self.carry_hold + 1, 0
                        )
                        full = (self.carry_hold >= self.cfg["hold_steps"]) & (
                            progress >= 0.5
                        )
                        reward += 3.0 * (full & ~self.carry_goal)
                        self.carry_goal |= full
                        if self.cfg["transport_domain"]:
                            moved = (progress >= 0.5) & airborne
                            reward += 2.0 * (moved & ~self.transport_awarded)
                            self.transport_awarded |= moved
                            reward += 0.8 * (self.armor_lifted & ~previously_lifted)
                            reward += 0.035 * airborne * progress.clamp(0.0, 1.0)

                        reward += 0.032 * airborne * torch.exp(-1.5 * err)
                        reward += (
                            0.06 * airborne * (self.prev_error - err).clamp(-0.3, 0.3)
                        )
                        reward -= (
                            1.25 if not self.cfg["adaptive"] else 0.5
                        ) * first_drop
                        contact_metrics["continuous_carry_success"] = (
                            self.carry_goal.float()
                        )
                    if self.cfg["adaptive"]:
                        # 防止通过推物体获得进度回报，抬起后奖励持续支撑并惩罚首次掉落。
                        reward += (
                            0.04
                            * clean_support
                            * (height / 0.10).clamp(0, 1)
                            * torch.exp(-2 * err)
                        )
                        reward -= 2.0 * first_drop

                goal_bottom = self.goal[:, 2] - support_height(
                    self.kind, self.size, self.goal_rot
                )
                support = torch.where(
                    goal_bottom > 0.05, (height / 0.05).clamp(0, 1), 1.0
                )
                reward += (
                    0.025
                    * coverage
                    * (0.15 + 0.85 * support)
                    * (0.2 + 0.8 * torch.exp(-err))
                    * (~self.chassis_touched)
                )
                reward -= 2.0 * first_hit + 0.05 * hit
        self.prev_error.copy_(err)
        self.prev_approach.copy_(approach)
        timeout = self.episode_length_buf >= self.max_episode_length
        success_end = self.held & self.terminate_on_success
        unsafe_end = (
            (self.chassis_touched | self.endpoint_touched)
            & self.cfg["grasp_reward"]
            & self.auto_reset
        )
        done = timeout | success_end | self.tipped | unsafe_end
        extras = dict(
            time_outs=timeout & ~success_end & ~self.tipped & ~unsafe_end,
            metrics=dict(
                **contact_metrics,
                error_m=raw,
                log_error=err,
                height_m=height,
                travel_m=travel,
                grip_distance_m=grip_distance,
                lifted_fraction=(height > 0.05).float(),
            ),
        )
        if self.auto_reset and (ids := done.nonzero().flatten()).numel():
            extras["episodes"] = {
                k: getattr(self, k)[ids].clone()
                for k in (
                    "reached",
                    "held",
                    "dropped",
                    "tipped",
                    "max_height",
                    "max_travel",
                    "chassis_touched",
                )
            }
            if self.cfg["armor_profile"] is not None:
                extras["episodes"].update(
                    endpoint_touched=self.endpoint_touched[ids].clone(),
                    armor_lifted=self.armor_lifted[ids].clone(),
                )
            if p.history_t[ids].any():
                raise RuntimeError("MuJoCo Warp 接触或约束缓冲区溢出")
            self.reset(ids)
        return self.get_observations(), reward, done, extras
