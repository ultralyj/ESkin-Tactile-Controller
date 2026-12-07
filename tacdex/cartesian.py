"""用双腕任务空间表示执行器动作，观测与示教标签使用独立接口。"""

import math

import torch
from rsl_rl.models import MLPModel
from torch import nn

from .cloud import box_rotation
from .demonstrator import wrap
from .feedback import ObservedKinematics


class CartesianObservation(ObservedKinematics):
    """从两份箱面云与本体感知生成策略特征和运动学映射。"""

    def __init__(self, n, device, model, ready, limits):
        super().__init__(n, device, model, ready, limits)
        self.ticks = torch.full((n,), -1, device=device, dtype=torch.long)
        self.anchor = torch.zeros(n, 3, device=device)
        self.side = torch.zeros_like(self.anchor)
        self.anchor_yaw = torch.zeros_like(self.yaw)
        self.heading = torch.zeros_like(self.yaw)
        self.integral = torch.zeros_like(self.anchor)
        self.spin = torch.zeros_like(self.anchor)
        self.wrist_frame = torch.eye(3, device=device).repeat(n, 2, 1, 1)
        self.ids = torch.arange(n, device=device)
        self.adaptive = False
        self.recovery = False
        self.failed_lift_steps = torch.zeros_like(self.ticks)
        self.arm_geometry = None
        self.armor_profile = None
        self.armor_gains = None
        self.armor_trim = None
        self.armor_motion_damping = None
        self.ready, self.limits = ready, limits
        self.trim_fraction = torch.zeros_like(self.yaw)
        self.grip_bias = torch.zeros(n, 12, device=device)
        self.profile = None
        self.placement = None
        self.transport = None
        self.reach = torch.zeros_like(self.yaw)
        self.previous_gap = torch.full_like(self.yaw, torch.nan)
        self.gap_rate = torch.zeros_like(self.yaw)
        self.adjust = None
        self.approach_normal = torch.zeros(n, 2, device=device)
        self.reverse_drive = torch.zeros(n, dtype=torch.bool, device=device)
        self.on_approach = torch.zeros(n, dtype=torch.bool, device=device)

    def use_grasp_profile(self, profile):
        """配置夹持与运输姿态。

        Args:
            profile: 前六项依次为停车净空、腕高、额外夹紧、腕深（m）、
                屈腕及前臂滚转（rad）。可追加运输箱底参考高度（m）、
                线/角速度上限比例和每拍速度变化上限比例，形状 [6]、[10]
                或按世界排列的对应张量。十四项格式再追加末段净空（m）、转速比例、
                减速距离（m）及姿态积分限幅（rad）。五项历史格式默认零滚转。
        """
        self.placement = None
        self.transport = None
        self.profile = None
        if profile is not None:
            value = torch.as_tensor(
                profile, dtype=self.yaw.dtype, device=self.yaw.device
            )
            if (
                value.ndim not in (1, 2)
                or value.shape[-1] not in (5, 6, 10, 14)
                or not torch.isfinite(value).all()
            ):
                raise ValueError("夹持配置需要 5、6、10 或 14 个有限数值")
            if value.ndim == 2 and value.shape[0] not in (1, len(self.yaw)):
                raise ValueError("夹持参数的行数与环境个数不一致")
            if value.shape[-1] == 14:
                if (value[..., 12] <= 0).any() or (value[..., 11:14] < 0).any():
                    raise ValueError("放置减速距离须为正，速度与角度限幅须非负")
                self.placement = value[..., 10:].expand(len(self.yaw), 4)
                value = value[..., :10]
            if value.shape[-1] == 10:
                if (value[..., 7:10] <= 0).any():
                    raise ValueError("运输速度及每拍速度变化限幅须为正")
                self.transport = value[..., 6:].expand(len(self.yaw), 4)
                value = value[..., :6]
            if value.shape[-1] == 5:
                value = torch.nn.functional.pad(value, (0, 1))
            self.profile = value.expand(len(self.yaw), 6)

    def use_armor(self, profile):
        """配置前臂甲参考点和腕端回折姿态。

        Args:
            profile: [6] 或 [B,6]，依次为距腕轴向近端的距离、向底盘侧偏移、
                高度修正、半臂距修正（m）、前臂滚转和屈腕角（rad）。
                可追加九维末段参数，依次为切换停车距离（m）、平移和高度增益、
                转动增益、夹持偏置保留比例、转腕增益、底盘纵向增益（1/m）、
                单侧压紧位移（m）与俯仰至纵向的补偿（m/rad）。
        """
        self.armor_gains = self.armor_trim = None
        if profile is None:
            self.armor_profile = None
            return
        if self.profile is None:
            raise ValueError("盔甲抱箱需要停车与夹持几何配置")
        value = torch.as_tensor(profile, dtype=self.yaw.dtype, device=self.yaw.device)
        if (
            value.ndim not in (1, 2)
            or value.shape[-1] not in (6, 15)
            or (value.ndim == 2 and value.shape[0] not in (1, len(self.yaw)))
            or not torch.isfinite(value).all()
        ):
            raise ValueError("每个实例需要六维盔甲姿态，可追加九维末段控制参数")
        self.armor_profile = value[..., :6].expand(len(self.yaw), 6)
        if value.shape[-1] == 15:
            if (value[..., 6] <= 0).any():
                raise ValueError("末段切换距离须大于零")
            self.armor_gains = value[..., 6:].expand(len(self.yaw), 9)

    def use_armor_motion_damping(self, profile):
        """配置由点云误差时序估计的末段阻尼。

        Args:
            profile: 形状 [6]。依次为平移和转动阻尼时间（s）、滤波系数、
                误差变化率限幅（m/s 与 rad/s 共用数值）、底盘减速比例和
                触发两轮减速的停车距离（m）。传入 None 关闭阻尼。
        """
        self.armor_motion_damping = None
        if profile is None:
            return
        if self.armor_gains is None or self.transport is None:
            raise ValueError("点云阻尼需要末段盔甲配置与运输参数")
        params = self.ready.new_tensor(profile)
        if params.shape != (6,) or not torch.isfinite(params).all():
            raise ValueError("点云阻尼需要六个有限的标定参数")
        if (
            (params < 0).any()
            or not 0 < params[2] <= 1
            or params[3] == 0
            or params[4] > 1
            or params[5] == 0
        ):
            raise ValueError("点云阻尼的滤波、限速或停车距离超出范围")
        self.armor_motion_damping = params
        self.previous_trim_error = self.ready.new_zeros(len(self.yaw), 6)
        self.trim_error_rate = torch.zeros_like(self.previous_trim_error)
        self.trim_tracking = torch.zeros_like(self.yaw, dtype=torch.bool)

    def _reset_armor_motion(self, ids):
        if self.armor_motion_damping is not None:
            self.previous_trim_error[ids] = self.trim_error_rate[ids] = 0
            self.trim_tracking[ids] = False

    def _damp_armor_motion(self, carry, distance):
        position_gain, rotation_gain, blend, limit, slowdown, near = (
            self.armor_motion_damping.unbind()
        )
        error = self.armor_trim[:, 22:28]
        active = carry & (self.trim_fraction > 0.12)
        previous = torch.where(
            (self.trim_tracking & active)[:, None], self.previous_trim_error, error
        )
        rate = ((error - previous) * 50).clamp(-limit, limit)
        self.previous_trim_error.copy_(error)
        self.trim_error_rate.lerp_(rate, blend)
        self.trim_tracking.copy_(active)
        gain = torch.stack((rotation_gain, position_gain)).repeat_interleave(3)
        error.add_(self.trim_error_rate * gain * active[:, None])
        self.adjust[:, 21:23] *= (1 - slowdown * (active & (distance < near)))[:, None]

    def new_target(self, ids):
        """清除选中实例的末段抱持修正，使其可以驶向新的世界系目标。"""
        if self.armor_gains is not None:
            self.trim_fraction[ids] = 0
            self.grip_bias[ids] = 0
        self._reset_armor_motion(ids)

    def reset(self, ids):
        self.yaw[ids] = 0
        self.ticks[ids] = -1
        self.failed_lift_steps[ids] = 0
        self.trim_fraction[ids] = 0
        self.grip_bias[ids] = 0
        self.approach_normal[ids] = 0
        self.on_approach[ids] = False
        self.reverse_drive[ids] = False
        self.previous_gap[ids] = torch.nan
        self.gap_rate[ids] = 0
        self.integral[ids] = self.spin[ids] = 0
        self.anchor[ids] = self.side[ids] = 0
        self.anchor_yaw[ids] = self.heading[ids] = 0
        self.wrist_frame[ids] = torch.eye(3, device=self.yaw.device)
        self._reset_armor_motion(ids)

    def _park_at_face(self, box, rel, size, frame, to_local):
        """用箱面法线引导差速底盘进场，两臂沿箱侧合拢。"""
        # 在首次观测时选择朝向机器人的箱面，将其外法线保存在里程计系。
        # 箱面正对底盘时，两小臂可贴合一对平行侧面，箱角也更少扫过车体。
        direction = torch.nn.functional.normalize(-box[:, :2], dim=1)
        axes = rel[:, :2] if self.adaptive else rel[:, :2, :2]
        alignment = (direction[:, :, None] * axes).sum(1)
        face = alignment.abs().argmax(1)
        normal = rel[self.ids, :2, face] * alignment[self.ids, face, None].sign()
        normal = torch.nn.functional.normalize(normal, dim=1)
        if self.primitives:
            normal = torch.where((size[:, 0] == size[:, 1])[:, None], direction, normal)
        if self.adaptive:
            # 横放桶从桶壁接近，双臂分别靠住两端盖。
            barrel = (size[:, 0] == size[:, 1]) & (
                (size[:, 2] - size[:, 0]).abs() > 1e-4
            )
            transverse = torch.stack((-rel[:, 1, 2], rel[:, 0, 2]), 1)
            transverse = torch.nn.functional.normalize(transverse, dim=1)
            transverse *= torch.where(
                (transverse * direction).sum(1, keepdim=True) >= 0, 1.0, -1.0
            )
            normal = torch.where(
                (barrel & (rel[:, 2, 2].abs() < 0.6))[:, None], transverse, normal
            )
        initial = self.approach_normal.norm(dim=1) < 0.5
        measured = (frame[:, :2, :2] @ normal[:, :, None]).squeeze(2)
        self.approach_normal = torch.where(
            initial[:, None], measured, self.approach_normal
        )
        normal = (to_local[:, :2, :2] @ self.approach_normal[:, :, None]).squeeze(2)
        depth = ((normal[:, :, None] * rel[:, :2]).sum(1).abs() * size).sum(1) / 2
        if self.primitives:
            depth = torch.where(size[:, 0] == size[:, 1], size[:, 0] / 2, depth)
        if self.adaptive:
            direction3 = torch.nn.functional.pad(normal, (0, 1))
            depth = self.support(rel, size, direction3)

        dock_radius = (depth + 0.28 + self.profile[:, 0]).clamp_min(0.50)
        waypoint = box[:, :2] + normal * dock_radius[:, None]
        tangent = torch.stack((-normal[:, 1], normal[:, 0]), 1)
        cross_track = (tangent * waypoint).sum(1)
        axial = (-normal * waypoint).sum(1)
        staging = waypoint + 0.34 * normal
        self.on_approach |= (staging.norm(dim=1) < 0.11) | (
            (cross_track.abs() < 0.07) & (axial >= -0.03)
        )
        aim = torch.where(self.on_approach[:, None], box[:, :2], staging)
        heading_wp = torch.atan2(aim[:, 0], -aim[:, 1])
        distance_wp = torch.where(
            self.on_approach, box[:, :2].norm(dim=1) - dock_radius, staging.norm(dim=1)
        )
        approach_speed = (5.0 * distance_wp).clamp(-0.4, 1) * (
            1 - heading_wp.abs() * 1.7
        ).clamp(0, 1)
        approach_turn = (3.5 * heading_wp).clamp(-1, 1)
        dock = (
            (self.ticks < 0)
            & self.on_approach
            & (distance_wp.abs() < 0.040)
            & (heading_wp.abs() < 0.068)
        )
        return dock_radius, dock, approach_speed, approach_turn

    @staticmethod
    def support(rel, size, direction):
        """计算识别外形在测量方向上的半径，大小 [B]，单位 m。"""
        projection = (direction[:, None, :] @ rel).squeeze(1)
        box = (projection.abs() * size).sum(1) / 2
        cylinder = (
            projection[:, :2].norm(dim=1) * size[:, 0]
            + projection[:, 2].abs() * size[:, 2]
        ) / 2
        round_ = size[:, 0] == size[:, 1]
        sphere = round_ & ((size[:, 2] - size[:, 0]).abs() < 1e-4)
        return torch.where(sphere, size[:, 0] / 2, torch.where(round_, cylinder, box))

    def _chassis_clearance(self, box, rel, size):
        """从点云估计箱底高度、水平间隙和 160 ms 后的接近余量，单位 m。"""
        # 用当前点云拟合的箱体支撑半径和底盘外包围矩形估计平面净空。
        extent = (rel[:, :2].abs() * size[:, None]).sum(2) / 2
        if self.adaptive:
            x, y = (
                torch.eye(3, device=box.device)[:2].expand(len(box), -1, -1).unbind(1)
            )
            extent = torch.stack(
                (self.support(rel, size, x), self.support(rel, size, y)), 1
            )
        gaps = box[:, :2].abs() - extent - box.new_tensor([0.20, 0.28])
        measured_bottom = box[:, 2] - (rel[:, 2].abs() * size).sum(1) / 2
        if self.adaptive:
            measured_bottom = box[:, 2] - self.support(
                rel, size, box.new_tensor([0, 0, 1]).expand_as(box)
            )
        # 采用车轴及箱面水平法线作为分离轴，消除斜对角时投影重叠的假警。
        axes_xy = torch.nn.functional.normalize(rel[:, :2, :2], dim=1)
        box_support = (
            (axes_xy.transpose(1, 2) @ rel[:, :2]).abs() * size[:, None]
        ).sum(2) / 2
        chassis_support = (
            axes_xy.abs() * box.new_tensor([0.20, 0.28])[None, :, None]
        ).sum(1)
        face_gaps = (
            (box[:, :2, None] * axes_xy).sum(1).abs() - box_support - chassis_support
        )
        separation = torch.maximum(gaps.amax(1), face_gaps.amax(1))
        if self.adaptive:
            separation = torch.where(size[:, 0] == size[:, 1], gaps.amax(1), separation)

        rate = torch.nan_to_num((separation - self.previous_gap) / 0.02).clamp(
            -1.5, 1.5
        )
        self.gap_rate = 0.65 * self.gap_rate + 0.35 * rate
        self.previous_gap = separation
        forecast = separation + 0.16 * self.gap_rate.clamp(max=0)
        return gaps, separation, measured_bottom, forecast

    def observe(self, cloud, proprio):
        """输出底盘偏航系几何特征和双腕雅可比逆映射，位置单位为米。"""
        shape, state = self.measure(cloud, proprio)
        (
            q,
            base,
            _base_rotation,
            obj,
            current_R,
            goal,
            goal_R,
            size,
            links,
            axes,
            tip_R,
        ) = state
        yaw = self.yaw
        frame = box_rotation(0 * yaw, 0 * yaw, yaw)
        to_local = frame.transpose(1, 2)
        local = lambda p: (to_local @ (p - base).unsqueeze(2)).squeeze(2)
        box, target = local(obj), local(goal)
        box[:, 2] += base[:, 2]
        target[:, 2] += base[:, 2]
        rel = to_local @ current_R
        side_axes = rel[:, 0] if self.adaptive else rel[:, 0, :2]
        axis_id = side_axes.abs().argmax(1)
        axis = rel[self.ids, :, axis_id] * rel[self.ids, 0, axis_id, None].sign()
        half_side = axis * size[self.ids, axis_id, None] / 2
        if self.adaptive:
            sym = size[:, 0] == size[:, 1]
            point = box.new_tensor([1, 0, 0]).expand_as(box)
            half_side = torch.where(
                sym[:, None], point * self.support(rel, size, point)[:, None], half_side
            )
            top = self.support(rel, size, box.new_tensor([0, 0, 1]).expand_as(box))
            sphere = sym & ((size[:, 2] - size[:, 0]).abs() < 1e-4)
            self.arm_geometry = torch.stack((top, sphere, sym), 1)
        dock_radius = 0.52
        if self.profile is not None:
            dock_radius, dock, approach_speed, approach_turn = self._park_at_face(
                box, rel, size, frame, to_local
            )
            gaps, separation, measured_bottom, forecast = self._chassis_clearance(
                box, rel, size
            )
        else:
            dock = (
                (self.ticks < 0)
                & (box[:, 0].abs() < 0.055)
                & ((box[:, 1] + dock_radius).abs() < 0.05)
            )
        if self.recovery:
            target_clearance = target[:, 2] - self.support(
                to_local @ goal_R, size, box.new_tensor([0, 0, 1]).expand_as(box)
            )
            missed = (
                (self.ticks >= 163)
                & (measured_bottom < 0.025)
                & (target_clearance > 0.06)
                & ((target - box).norm(dim=1) > 0.08)
            )
            self.failed_lift_steps = torch.where(missed, self.failed_lift_steps + 1, 0)
            retry = self.failed_lift_steps == 25
            # 重试从当前目标和点云重新找进场面，保留本体里程计系。
            self.ticks.masked_fill_(retry, -1)
            self.approach_normal.masked_fill_(retry[:, None], 0)
            self.on_approach &= ~retry
            self.reverse_drive &= ~retry
            self.integral.masked_fill_(retry[:, None], 0)
            self.spin.masked_fill_(retry[:, None], 0)
            self.trim_fraction.masked_fill_(retry, 0)
            self.grip_bias.masked_fill_(retry[:, None], 0)
            if self.armor_motion_damping is not None:
                self.previous_trim_error.masked_fill_(retry[:, None], 0)
                self.trim_error_rate.masked_fill_(retry[:, None], 0)
                self.trim_tracking &= ~retry
        self.ticks = torch.where(dock, 0, self.ticks)
        self.anchor[dock], self.side[dock], self.heading[dock] = (
            box[dock],
            half_side[dock],
            yaw[dock],
        )
        self.anchor_yaw[dock] = torch.atan2(current_R[:, 1, 0], current_R[:, 0, 0])[
            dock
        ]
        docked = self.ticks >= 0
        tick = self.ticks.float()
        close = ((tick - 40) / 45).clamp(0, 1)
        lift = ((tick - 95) / 50).clamp(0, 1)
        lower = ((tick - 3) / 34).clamp(0, 1)
        carry = tick >= 145
        turn = tick >= 91
        delta = torch.atan2(goal_R[:, 1, 0], goal_R[:, 0, 0]) - self.anchor_yaw
        if self.primitives:
            delta = torch.where(size[:, 0] == size[:, 1], 0.0, delta)
        target_heading = self.heading + 0.5 * torch.atan2(
            (2 * delta).sin(), (2 * delta).cos()
        )
        yaw_error = wrap(target_heading - yaw)
        park_R = box_rotation(0 * yaw, 0 * yaw, yaw_error)
        offset = self.anchor[:, :2]
        if self.placement is not None:
            # 预留落箱与最终转动的空间，将停车点与双腕参考同步向外移。
            final_rel = park_R.transpose(1, 2) @ to_local @ goal_R
            reach_needed = 0.30 + (final_rel[:, 1].abs() * size).sum(1) / 2
            widen = (
                reach_needed + self.placement[:, 0] - self.anchor[:, 1].abs()
            ).clamp(0, 0.13)
            widen += self.placement[:, 0] * 0.5
            offset = torch.stack((offset[:, 0], offset[:, 1] - widen), 1)
        park = target[:, :2] - (park_R[:, :2, :2] @ offset[:, :, None]).squeeze(2)
        distance = park.norm(dim=1)
        bearing = torch.atan2(box[:, 0], -box[:, 1])
        approach_distance = box[:, :2].norm(dim=1)
        park_bearing = torch.atan2(park[:, 0], -park[:, 1])
        reverse = park_bearing.abs() > math.pi / 2
        steer = wrap(park_bearing + reverse * math.pi)
        near = carry & (distance < 0.06)
        if self.transport is not None:
            # 搬运段先给箱底留出高度，接近最终停车位置后平滑恢复目标高度。
            target_bottom = target[:, 2] - (goal_R[:, 2].abs() * size).sum(1) / 2
            transit = ((distance - 0.07) / 0.28).clamp(0, 1)
            target[:, 2] += (
                (self.transport[:, 0] - target_bottom).clamp(0, 0.22) * transit * docked
            )
        if self.transport is not None:
            # 对停车点做连续位姿跟踪，入位前已逐渐转向目标朝向。
            # 保留倒车方向迟滞，避免横向停车点附近反复切换前进和倒车。
            self.reverse_drive = torch.where(
                park_bearing.abs() > 1.75,
                True,
                torch.where(park_bearing.abs() < 1.38, False, self.reverse_drive),
            )
            alpha = wrap(park_bearing + self.reverse_drive * math.pi)
            beta = wrap(yaw_error - alpha)
            speed = (4.8 * distance).clamp(max=1) * alpha.cos().clamp_min(0).square()
            speed *= torch.where(self.reverse_drive, -1.0, 1.0)
            angle = 3 * alpha - 1.25 * beta.clamp(-1.25, 1.25)
            park_speed = torch.where(distance > 0.018, speed, 0)
            park_turn = torch.where(distance > 0.050, angle, 3.2 * yaw_error).clamp(
                -1, 1
            )
        if self.placement is not None:
            damping = ((distance - 0.035) / self.placement[:, 2]).clamp(0, 1)
            final_turn = (2.2 * yaw_error).clamp(
                -self.placement[:, 1], self.placement[:, 1]
            )
            park_turn = damping * park_turn + (1 - damping) * final_turn
            park_speed = damping * park_speed + (1 - damping) * (
                -3.4 * park[:, 1]
            ).clamp(-0.45, 0.45)
            near = carry & (distance < 0.08)
        placement = target - box
        self.integral[:, 2] += torch.where(carry, 0.025 * placement[:, 2], 0)
        self.integral[:, :2] += torch.where(
            (carry & (distance < 0.08))[:, None], 0.035 * placement[:, :2], 0
        )
        self.integral.clamp_(-0.11, 0.13)
        sym = q.new_tensor([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
        candidates = (goal_R[:, None] * sym[None, :, None, :]) @ current_R[
            :, None
        ].transpose(-1, -2)
        rot = candidates[
            self.ids, candidates.diagonal(dim1=-2, dim2=-1).sum(-1).argmax(1)
        ]
        angular = (to_local @ skew_vector(rot).unsqueeze(2)).squeeze(2)
        if self.adaptive:
            a, b = rel[:, :, 2], (to_local @ goal_R)[:, :, 2]
            b = torch.where((a * b).sum(1, keepdim=True) >= 0, b, -b)
            barrel_bias = torch.linalg.cross(a, b)
            angular = torch.where(self.arm_geometry[:, 2:].bool(), barrel_bias, angular)
            angular = torch.where(self.arm_geometry[:, 1:2].bool(), 0.0, angular)

        aligning = carry & (distance < 0.14)
        self.spin += 0.020 * angular * aligning[:, None]
        self.spin.clamp_(-1.15, 1.15)
        if self.placement is not None:
            limit_angle = self.placement[:, 3] + (1 - goal_R[:, 2, 2].abs()) * 0.7
            self.spin = self.spin.clamp(-limit_angle[:, None], limit_angle[:, None])
        # 预抓取、夹紧和运输是同一固定任务内的时间观测。没有将示教的腕目标传给策略。
        context = torch.cat(
            (
                torch.stack((docked, lower, close, lift, carry, near, aligning), 1),
                box[:, 2:3],
                target[:, 2:3],
                size[:, 2:3],
                self.anchor[:, 2:3],
                self.side,
                placement.clamp(-0.25, 0.25),
                self.integral,
                angular * aligning[:, None],
                self.spin,
                torch.stack(
                    (
                        approach_distance - dock_radius,
                        bearing,
                        distance,
                        steer,
                        reverse,
                        yaw_error,
                        distance > 0.015,
                        distance > 0.035,
                    ),
                    1,
                ),
            ),
            1,
        )
        # 雅可比只依赖当前机器人姿态；目标位移由策略在每个控制步独立预测。
        controlled = links[:, :, -1]
        if self.armor_profile is not None:
            depth = self.armor_profile[:, 0, None, None]
            # link4 的 -Z 指向肘，link5 关节轴与 link4 的 +Y 重合。
            radial = (0.077 - 0.26 * depth).clamp(0.006, 0.066)
            controlled = links[:, :, 3] - depth * axes[:, :, 3] - radial * axes[:, :, 4]
        tip = (to_local[:, None] @ (controlled - base[:, None]).unsqueeze(-1)).squeeze(
            -1
        )
        tip[:, :, 2] += base[:, None, 2]
        tip_rot = to_local[:, None] @ tip_R
        snap = self.ticks == 90
        self.wrist_frame[snap] = tip_rot[snap]
        jac = torch.cross(axes, controlled[:, :, None] - links, dim=-1).transpose(
            -1, -2
        )
        linear = to_local[:, None] @ jac
        full = torch.cat(
            (linear, 0.14 * (to_local[:, None] @ axes.transpose(-1, -2))), 2
        )

        def inverse(a):
            at = a.transpose(-1, -2)
            regularized = a @ at + 0.0008 * torch.eye(a.size(-2), device=q.device)
            return torch.linalg.solve(regularized, a).transpose(-1, -2)

        kine = torch.cat(
            (
                tip.flatten(1),
                tip_rot.flatten(1),
                self.wrist_frame.flatten(1),
                inverse(linear[:, :, :, :3]).flatten(1),
                inverse(full).flatten(1),
                (turn if self.armor_profile is None else torch.zeros_like(turn))[
                    :, None
                ],
                q.flatten(1),
            ),
            1,
        )
        if self.profile is not None:
            self.reach[dock] = -box[dock, 1] - 0.50
            reach = torch.where(docked, self.reach, dock_radius - 0.52)
            if self.placement is not None:
                reach = reach + widen * lift
            # 附加量的列序依次为腕伸距、腕高、夹紧量、腕深、屈腕、横纵隙、
            # 箱心 y、进场线/角速度、箱心 x、分离轴净空、箱底高度、前臂滚转、预测净空。
            self.adjust = torch.cat(
                (
                    reach[:, None],
                    self.profile[:, 1:5],
                    gaps,
                    box[:, 1:2],
                    approach_speed[:, None],
                    approach_turn[:, None],
                    box[:, :1],
                    separation[:, None],
                    measured_bottom[:, None],
                    self.profile[:, 5:6],
                    forecast[:, None],
                ),
                1,
            )
            if self.transport is not None:
                # 上一拍的实际执行指令是本体观测的最后两维，约束运输阶段的加速度。
                self.adjust = torch.cat(
                    (
                        self.adjust,
                        self.transport[:, 1:],
                        proprio[:, -2:],
                        carry[:, None],
                        park_speed[:, None],
                        park_turn[:, None],
                    ),
                    1,
                )
        if self.armor_gains is not None:
            # 只从点云箱底和本体观测判断切换时机。记录负载状态下的指令偏置。
            enable = (
                carry & (distance < self.armor_gains[:, 0]) & (measured_bottom > 0.055)
            )
            begin = enable & (self.trim_fraction == 0)
            previous = proprio[:, -14:-2]
            low, high = self.limits.unbind(1)
            setpoint = self.ready + previous * torch.where(
                previous >= 0, high - self.ready, self.ready - low
            )
            self.grip_bias = torch.where(
                begin[:, None],
                (setpoint - q.flatten(1)).clamp(-0.35, 0.35),
                self.grip_bias,
            )
            self.trim_fraction = (
                self.trim_fraction + 0.04 * (enable | (self.trim_fraction > 0))
            ).clamp_max(1)
            self.armor_trim = torch.cat(
                (
                    self.armor_gains,
                    self.trim_fraction[:, None],
                    self.grip_bias,
                    angular,
                    placement.clamp(-0.25, 0.25),
                    box,
                ),
                1,
            )
        self.ticks += docked.long()
        if self.armor_motion_damping is not None:
            self._damp_armor_motion(carry, distance)
        return shape, context, kine


def skew_vector(matrix):
    """从旋转矩阵末两维提取反对称部分的三维向量。"""
    return (
        torch.stack(
            (
                matrix[..., 2, 1] - matrix[..., 1, 2],
                matrix[..., 0, 2] - matrix[..., 2, 0],
                matrix[..., 1, 0] - matrix[..., 0, 1],
            ),
            -1,
        )
        * 0.5
    )


def decode(plan, kin, home, upper, lower, wrist_flex=None, forearm_roll=None):
    """将网络的双腕目标和底盘命令变为 [B,14] 关节绝对目标和速度指令。"""
    tip, rot, hold_rot, inv_xyz, inv_full, turn, q = kin.split(
        [6, 18, 18, 18, 72, 1, 12], 1
    )
    omega = plan[:, 6:9]
    angle = omega.norm(dim=1).clamp_min(1e-8)
    x, y, z = (omega / angle[:, None]).unbind(1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), 1).view(-1, 3, 3)
    twist = (
        torch.eye(3, device=plan.device)
        + angle.sin()[:, None, None] * skew
        + (1 - angle.cos())[:, None, None] * (skew @ skew)
    )
    off = (twist @ plan[:, 3:6, None]).squeeze(-1)
    target = plan[:, :3, None].transpose(1, 2) + torch.stack((off, -off), 1)
    err = target - tip.reshape(-1, 2, 3)
    q = q.reshape(-1, 2, 6)
    xyz = (inv_xyz.reshape(-1, 2, 3, 3) @ err.unsqueeze(-1)).squeeze(-1)
    first = torch.cat(
        (q[:, :, :3] + xyz.clamp(-0.4, 0.4), torch.zeros_like(q[:, :, 3:])), 2
    )
    if wrist_flex is not None:
        # 夹紧前调腕，使小臂/腕面的接触姿态可优化；夹住后沿用实测腕姿。
        first[:, :, 4] += wrist_flex if wrist_flex.ndim == 2 else wrist_flex[:, None]
    if forearm_roll is not None:
        first[:, :, 3] += (
            forearm_roll
            if forearm_roll.ndim == 2
            else forearm_roll[:, None] * plan.new_tensor([1, -1])
        )
    angular = skew_vector(
        twist[:, None]
        @ hold_rot.reshape(-1, 2, 3, 3)
        @ rot.reshape(-1, 2, 3, 3).transpose(-1, -2)
    )
    twist_err = torch.cat((err, 0.14 * angular), 2)
    delta = (inv_full.reshape(-1, 2, 6, 6) @ twist_err.unsqueeze(-1)).squeeze(-1)
    joint = torch.where(
        turn.bool()[:, :, None], q + delta.clamp(-0.4, 0.4), first
    ).flatten(1)
    relative = joint - home
    arm = relative / torch.where(relative >= 0, upper - home, home - lower)
    return torch.cat((arm, plan[:, 9:]), 1).clamp(-1, 1)


class WristPlanner(nn.Module):
    """以箱体对称性共享夹持宽度，用独立网络学习腕中心和底盘运动。"""

    def __init__(self):
        super().__init__()

        def head(inputs, outputs, width):
            return nn.Sequential(
                nn.Linear(inputs, width),
                nn.SiLU(),
                nn.Linear(width, width),
                nn.SiLU(),
                nn.Linear(width, outputs),
            )

        self.center = head(16, 3, 96)
        self.center_skip = nn.Linear(16, 3, bias=False)
        self.span = head(2, 1, 32)
        self.open_span = nn.Parameter(torch.zeros(1))
        self.rotation = nn.Linear(6, 3, bias=False)
        self.approach = head(2, 2, 64)
        self.drive = head(2, 2, 64)
        self.pivot = head(1, 1, 32)

    def forward(self, context):
        """从 [B,34] 几何与时间观测预测 11 维任务空间动作。"""
        docked = context[:, 0:1].bool()
        carry = context[:, 4:5].bool()
        near = context[:, 5:6]
        side = context[:, 11:14]
        placement = context[:, 14:17]
        offset_integral = context[:, 17:20]
        center_in = torch.cat(
            (
                context[:, :5],
                context[:, 7:11],
                placement[:, :2] * near,
                placement[:, 2:3] * carry,
                offset_integral,
                near,
            ),
            1,
        )
        center = self.center(center_in) + self.center_skip(center_in)
        width = side.norm(dim=1, keepdim=True)
        span = self.span(torch.cat((context[:, 2:3], width), 1))
        side = side / width.clamp_min(1e-8)
        open_side = torch.cat(
            (self.open_span.expand_as(width), torch.zeros_like(side[:, 1:])), 1
        )
        separation = torch.where(docked, span * side, open_side)
        rotation = self.rotation(context[:, 20:26])
        front = self.approach(context[:, 26:28])
        drive = self.drive(context[:, 28:30])
        reverse = context[:, 30:31].bool()
        pivot = self.pivot(context[:, 31:32])
        speed = torch.where(reverse, -drive[:, :1], drive[:, :1]) * context[:, 32:33]
        turning = torch.where(context[:, 33:34].bool(), drive[:, 1:], pivot)
        chassis = torch.where(docked, carry * torch.cat((speed, turning), 1), front)
        return torch.cat((center, separation, rotation, chassis), 1)


def protect_chassis(action, adjust):
    """依点云估计的脚印间隙限制向箱体逼近的线速度及窄间隙内的转向。"""
    xgap, box_y = adjust[:, 5], adjust[:, 7]
    gap, bottom = adjust[:, 14], adjust[:, 12]
    speed, turn = action[:, 12], action[:, 13]
    if adjust.shape[1] > 15:
        max_speed, max_turn, slew, prior_speed, prior_turn, carry = adjust[
            :, 15:21
        ].unbind(1)
        loaded = (bottom / 0.075).clamp(0, 1)
        v_max = max_speed * (0.08 + 0.92 * loaded)
        w_max = max_turn * (0.12 + 0.88 * loaded)
        v = speed.clamp(-v_max, v_max).clamp(prior_speed - slew, prior_speed + slew)
        w = turn.clamp(-w_max, w_max).clamp(prior_turn - slew, prior_turn + slew)
        speed = torch.where(carry.bool(), v, speed)
        turn = torch.where(carry.bool(), w, turn)
    # 最后施加净空约束，优先于速度平滑。
    ahead = torch.where(box_y < 0, 1.0, -1.0)
    approach = speed * ahead
    safe_margin = torch.where(bottom > 0.06, 0.021, 0.028)
    limit = ((gap - safe_margin) * 32).clamp(-1, 1)
    speed = (
        torch.where(
            (xgap < 0.04) & (bottom < 0.27), torch.minimum(approach, limit), approach
        )
        * ahead
    )
    turn_limit = torch.where(bottom < 0.27, ((gap + 0.005) * 35).clamp(0.30, 1), 1)
    return torch.cat(
        (action[:, :12], speed[:, None], turn.clamp(-turn_limit, turn_limit)[:, None]),
        1,
    )


def align_with_armor(action, kinematics, trim, home, upper, lower):
    """依据箱面位姿误差修正前臂甲接触点，同时维持夹紧。

    Args:
        action: [B,14] 归一化双臂和底盘指令。
        kinematics: 底盘偏航系的两臂运动学特征，位置单位 m。
        trim: [B,31] 标定增益、切换权重、负载角偏置和箱体位姿误差。
        home: [12] 双臂待机绝对角，单位 rad。
        upper: [12] 关节上限，单位 rad。
        lower: [12] 关节下限，单位 rad。

    Returns:
        [B,14] 归一化指令。两侧前臂甲按同一箱体刚体位移分别修正。
    """
    gains, blend, preload, angular, shift, box = trim.split([9, 1, 12, 3, 3, 3], 1)
    (
        _,
        xy_gain,
        z_gain,
        rot_gain,
        bias_gain,
        roll_gain,
        drive_gain,
        squeeze,
        pitch_gain,
    ) = gains.unbind(1)
    tip = kinematics[:, :6].reshape(-1, 2, 3)
    jac_inv = kinematics[:, 42:60].reshape(-1, 2, 3, 3)
    q = kinematics[:, -12:].reshape(-1, 2, 6)
    offset = tip - box[:, None]
    delta = (
        torch.linalg.cross(angular[:, None].expand_as(offset), offset)
        * rot_gain[:, None, None]
    )
    delta = delta + (shift * torch.stack((xy_gain, xy_gain, z_gain), 1))[:, None]
    delta[:, :, 1] += (pitch_gain * angular[:, 0])[:, None]
    direction = (
        torch.nn.functional.normalize(tip[:, 1] - tip[:, 0], dim=1) * squeeze[:, None]
    )
    delta = delta.clamp(-0.08, 0.08) + torch.stack((direction, -direction), 1)
    dq = (jac_inv @ delta.unsqueeze(-1)).squeeze(-1).clamp(-0.35, 0.35)
    near = (
        q[:, :, :3]
        + dq
        + preload.reshape(-1, 2, 6)[:, :, :3] * bias_gain[:, None, None]
    )
    arms = action[:, :12]
    nominal = home + arms * torch.where(arms >= 0, upper - home, home - lower)
    wrist = nominal.reshape(-1, 2, 6)[:, :, 3:].clone()
    wrist[:, :, 0] += (roll_gain * angular[:, 0])[:, None] * action.new_tensor([1, -1])
    relative = torch.lerp(nominal, torch.cat((near, wrist), 2).flatten(1), blend) - home
    command = relative / torch.where(relative >= 0, upper - home, home - lower)
    drive = torch.lerp(
        action[:, 12], (-drive_gain * shift[:, 1]).clamp(-0.35, 0.35), blend[:, 0]
    )
    return torch.cat((command, drive[:, None], action[:, 13:]), 1).clamp(-1, 1)


class CartesianModel(MLPModel):
    """学生预测两腕中心、分离矢量、旋转及两路底盘速度，经运动学输出关节角。"""

    def __init__(self, *args, planner_type="dense", task_residual=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.task_residual = task_residual
        if self.distribution is not None:
            self.planner = nn.Sequential(
                nn.Linear(34, 128),
                nn.SiLU(),
                nn.Linear(128, 128),
                nn.SiLU(),
                nn.Linear(128, 11),
            )
            if planner_type == "factorized":
                self.planner = WristPlanner()
            # PPO 微调在已经蒸馏的姿态前馈上学习小幅调整，所有部署指令依赖网络输出。
            self.register_buffer(
                "home",
                torch.tensor(
                    [-0.55, -1.3, -1.0, 0.0, 0.0, 0.0, 0.55, -1.3, -1.0, 0.0, 0.0, 0.0]
                ),
            )
            self.register_buffer(
                "upper", torch.tensor([3.107, 3.107, 2.531, 3.107, 3.107, 6.28] * 2)
            )
            self.register_buffer(
                "lower",
                torch.tensor([-3.107, -3.107, -3.107, -3.107, -3.107, -6.28] * 2),
            )
            self.register_buffer("scale", torch.tensor([0.005] * 12 + [0.035] * 2))
            last = [m for m in self.mlp.modules() if isinstance(m, nn.Linear)][-1]
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)
            self.planner.requires_grad_(False)

    def forward(self, obs, masks=None, hidden_state=None, stochastic_output=False):
        fit = self.mlp(self.get_latent(obs))
        if self.distribution is None:
            return fit
        plan = self.planner(obs["context"])
        flex = roll = None
        adjust = obs.get("grasp_adjust", None)
        if adjust is not None:
            context = obs["context"]
            closing = context[:, 2]
            center = plan[:, :3].clone()
            center[:, 1] -= adjust[:, 0] + adjust[:, 3] * context[:, 1]
            near_chassis = (0.065 - adjust[:, 14]).clamp(0, 0.09)
            center[:, 1] -= 1.15 * near_chassis * closing
            center[:, 2] += near_chassis * closing * (adjust[:, 12] < 0.25)
            center[:, 0] += (
                adjust[:, 10].clamp(-0.04, 0.04) * context[:, 1] * (1 - closing)
            )
            center[:, 2] += adjust[:, 1] * context[:, 1]
            separation = plan[:, 3:6]
            separation = (
                separation
                - torch.nn.functional.normalize(separation, dim=1)
                * ((adjust[:, 2] * closing)[:, None])
            )
            chassis = torch.where(context[:, :1].bool(), plan[:, 9:], adjust[:, 8:10])
            if adjust.shape[1] > 15:
                chassis = torch.where(context[:, 4:5].bool(), adjust[:, 21:23], chassis)
            plan = torch.cat((center, separation, plan[:, 6:9], chassis), 1)
            flex = adjust[:, 4] * context[:, 1]
            roll = adjust[:, 13] * context[:, 1]
            armor = obs.get("armor_profile", None)
            if armor is not None:
                center[:, 1] += armor[:, 1] * context[:, 1]
                center[:, 2] += armor[:, 2] * context[:, 1]
                separation = (
                    separation
                    + torch.nn.functional.normalize(separation, dim=1)
                    * (armor[:, 3] * closing)[:, None]
                )
                plan = torch.cat((center, separation, plan[:, 6:]), 1)
                geometry = obs.get("armor_geometry")
                if geometry is not None:
                    top, sphere, _ = geometry.unbind(1)
                    # 降到侧放物体的实际侧面高度，球体在赤道附近受力。
                    correction = torch.where(
                        sphere.bool(), -0.26, (0.88 * top - 0.26).clamp(-0.21, 0.035)
                    )
                    center[:, 2] += correction * context[:, 1]
                    center[:, 1] += sphere * 0.025 * context[:, 1]
                    separation -= (
                        torch.nn.functional.normalize(separation, dim=1)
                        * (0.03 * sphere * closing)[:, None]
                    )
                    plan = torch.cat((center, separation, plan[:, 6:]), 1)
                left_roll, left_flex = armor[:, 4], armor[:, 5]
                # 两件壳都向各自的局部 -Y 凸出。为使内侧同时对准箱面，右前臂须多转半圈。
                right_roll = torch.atan2(left_roll.sin(), -left_roll.cos())
                roll = torch.stack((left_roll, right_roll), 1)
                flex = torch.stack((left_flex, -left_flex), 1)
        if self.task_residual:
            # 在甲片空间调夹持质心、压紧量和目标转角，动作仍由逆运动学解为十二个关节。
            fit = fit.tanh()
            tracking = obs["context"][:, 0:1]
            squeeze = (
                torch.nn.functional.normalize(plan[:, 3:6], dim=1) * fit[:, 6:7] * 0.018
            )
            center_delta = fit[:, :3] * 0.055 * tracking
            plan = torch.cat(
                (
                    plan[:, :3] + center_delta,
                    plan[:, 3:6] + squeeze * tracking,
                    plan[:, 6:9] + fit[:, 3:6] * 0.22 * tracking,
                    plan[:, 9:] + fit[:, 9:11] * 0.12,
                ),
                1,
            )
            if roll is not None:
                roll = roll + fit[:, 11:13] * 0.18 * tracking
            if flex is not None:
                flex = flex + fit[:, 13:14] * 0.16 * tracking
        mean = decode(
            plan, obs["kinematics"], self.home, self.upper, self.lower, flex, roll
        )
        residual = self.scale * fit.tanh()
        adaptive = "armor_geometry" in obs
        if not adaptive and not self.task_residual:
            mean = mean + residual
        trim = obs.get("armor_trim", None)
        if trim is not None:
            if self.task_residual:
                trim = trim.clone()
                trim[:, 22:25] = trim[:, 22:25] + fit[:, 3:6] * 0.22
                trim[:, 25:28] = trim[:, 25:28] + center_delta
                trim[:, 7] = trim[:, 7] - fit[:, 6] * 0.018
            mean = align_with_armor(
                mean, obs["kinematics"], trim, self.home, self.upper, self.lower
            )
        if adaptive and not self.task_residual:
            mean = mean + 3 * residual
        if adjust is not None:
            mean = protect_chassis(mean, adjust)
        if stochastic_output:
            self.distribution.update(mean)
            return self.distribution.sample()
        return self.distribution.deterministic_output(mean)
