"""仅用外部点云和本体感知运行训练好的单箱策略。"""

import torch
from rsl_rl.utils import resolve_callable
from tensordict import TensorDict

from .deployment import load_policy
from .cloud import box_rotation, encode_pair
from .model import build_model


class BoxController:
    """接收世界系目标点云，在 50 Hz 下输出双臂绝对角和底盘速度。"""

    def __init__(self, checkpoint, worlds=1, device="cpu"):
        """载入策略和机器人静态运动学。

        Args:
            checkpoint: 本工程生成的受信任检查点或部署 JSON 路径。
            worlds: 独立机器人实例数。
            device: PyTorch 推理设备。
        """
        state = load_policy(checkpoint)
        self.device = torch.device(device)
        self.worlds = worlds
        self.cfg = state["config"]["ppo"]
        self.geometry = state["config"]["env"].get("geometry", False)
        self.d0 = state["config"]["env"].get("d0", 0.02)
        self.weights = state["algorithm"]["actor_state_dict"]
        self.actor = None
        self.all_ids = torch.arange(worlds, device=device)
        self.target_world = torch.zeros(worlds, 128, 3, device=device)
        self.has_target = torch.zeros(worlds, device=device, dtype=torch.bool)
        self.step_count = torch.zeros(worlds, device=device, dtype=torch.long)
        self.home = self.target_world.new_tensor(
            [-0.55, -1.3, -1, 0, 0, 0, 0.55, -1.3, -1, 0, 0, 0]
        )
        m, _ = build_model()
        self.limits = self.home.new_tensor(m.actuator_ctrlrange[2:].copy())
        self.observer = None
        if self.geometry in ("feedback", "cartesian"):
            from .cartesian import CartesianObservation
            from .feedback import ObservedFeedback

            measurement = (
                CartesianObservation
                if self.geometry == "cartesian"
                else ObservedFeedback
            )
            self.observer = measurement(worlds, self.device, m, self.home, self.limits)
            self.observer.primitives = bool(
                state["config"]["env"].get("primitives", False)
            )
            if self.geometry == "cartesian":
                self.observer.adaptive = bool(
                    state["config"]["env"].get("adaptive", False)
                )
                self.observer.recovery = bool(
                    state["config"]["env"].get("recovery", False)
                )
                self.observer.use_grasp_profile(
                    state["config"]["env"].get("grasp_profile")
                )
                self.observer.use_armor(state["config"]["env"].get("armor_profile"))
                self.observer.use_armor_motion_damping(
                    state["config"]["env"].get("armor_motion_damping")
                )
        elif self.geometry == "memory":
            from .geometry import GraspMemory

            self.observer = GraspMemory(worlds, self.device)

    @torch.inference_mode()
    def reset(self, ids=None):
        """清除指定实例的时序记忆，下一次执行前重新设置该实例的目标。"""
        ids = (
            self.all_ids
            if ids is None
            else torch.as_tensor(ids, device=self.device).reshape(-1)
        )
        self.step_count[ids] = 0
        self.has_target[ids] = False
        if self.observer is not None:
            self.observer.reset(ids)

    @torch.inference_mode()
    def set_target(self, points_world, ids=None):
        """更新持久保存的目标，允许在机器人运动期间换目标。

        Args:
            points_world: 世界系箱面点，单位 m，形状 [128,3] 或 [B,128,3]。
            ids: 要更新的实例，默认更新全部。
        """
        ids = (
            self.all_ids
            if ids is None
            else torch.as_tensor(ids, device=self.device).reshape(-1)
        )
        pts = torch.as_tensor(points_world, device=self.device, dtype=self.home.dtype)
        if pts.ndim == 2:
            pts = pts.expand(len(ids), -1, -1)
        if pts.shape != (len(ids), 128, 3) or not torch.isfinite(pts).all():
            raise ValueError("目标需要 128 个有限的三维点")
        if self.geometry == "cartesian" and self.observer.armor_gains is not None:
            changed = (self.target_world[ids] != pts).any(dim=(1, 2))
            self.observer.new_target(ids[changed])
        self.target_world[ids] = pts
        self.has_target[ids] = True

    @torch.inference_mode()
    def act(self, current_world, base_xyz, base_yaw, proprio):
        """由当前观测给出执行器命令，每个控制周期调用一次。

        Args:
            current_world: 世界系当前箱面点 [B,128,3]，单位 m。
            base_xyz: 世界系底盘位置 [B,3]，单位 m。
            base_yaw: 底盘在世界系的偏航角 [B]，单位 rad。
            proprio: [B,47]，顺序为 12 轴关节位置（rad）、12 轴关节速度
                （rad/s）、底盘偏航系线速度（m/s）、底盘机体系角速度（rad/s）、
                机体系世界竖直单位向量和前一拍归一化动作（14 维）。

        Returns:
            归一化动作 [B,14]。前 12 维对应双臂绝对目标角，最后两维
            分别对应前向与偏航速度。使用 physical_targets 取得物理单位。
        """
        if not self.has_target.all():
            raise ValueError("请先为每个实例设置目标")
        cur, base, yaw, prop = [
            torch.as_tensor(x, device=self.device, dtype=self.home.dtype)
            for x in (current_world, base_xyz, base_yaw, proprio)
        ]
        n = self.worlds
        if (cur.shape, base.shape, yaw.shape, prop.shape) != (
            (n, 128, 3),
            (n, 3),
            (n,),
            (n, 47),
        ):
            raise ValueError("当前点云、底盘位置、偏航或本体状态形状错误")
        frame = box_rotation(yaw * 0, yaw * 0, yaw)
        return self.act_local(
            (cur - base[:, None]) @ frame,
            (self.target_world - base[:, None]) @ frame,
            prop,
        )

    @torch.inference_mode()
    def act_local(self, current, target, proprio):
        """处理已转换到底盘偏航系的两份 [B,128,3] 米制张量和 [B,47] 本体感知。"""
        cloud = encode_pair(current, target, self.d0)
        fields = dict(cloud=cloud, proprio=proprio)
        if self.geometry == "cartesian":
            fields["geometry"], fields["context"], fields["kinematics"] = (
                self.observer.observe(cloud, proprio)
            )
            if self.observer.adjust is not None:
                fields["grasp_adjust"] = self.observer.adjust
            if self.observer.armor_profile is not None:
                fields["armor_profile"] = self.observer.armor_profile
            if self.observer.arm_geometry is not None:
                fields["armor_geometry"] = self.observer.arm_geometry
            if self.observer.armor_trim is not None:
                fields["armor_trim"] = self.observer.armor_trim
        elif self.geometry == "feedback":
            fields["geometry"], fields["reference"] = self.observer.observe(
                cloud, proprio
            )
        elif self.geometry:
            from .geometry import box_features

            shape = box_features(cloud)
            fields["geometry"] = (
                self.observer.observe(shape, self.step_count)
                if self.geometry == "memory"
                else shape
            )
        obs = TensorDict(fields, batch_size=[self.worlds])
        if self.actor is None:
            options = dict(self.cfg["actor"])
            cls = resolve_callable(options.pop("class_name"))
            self.actor = cls(obs, self.cfg["obs_groups"], "actor", 14, **options).to(
                self.device
            )
            self.actor.load_state_dict(self.weights)
            self.actor.eval()
            self.weights = None
        self.step_count += 1
        return self.actor(obs).clamp(-1, 1)

    def physical_targets(self, actions):
        """把 [B,14] 归一化动作转换为双臂绝对角（rad）、前向（m/s）和偏航（rad/s）速度。"""
        from .model import action_targets

        return action_targets(actions, self.home, self.limits)
