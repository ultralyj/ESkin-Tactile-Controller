"""仅依赖流式点云、本体感知和机器人静态几何的搬运参照。"""

import mujoco
import numpy as np
import torch
from .cloud import box_rotation
from .demonstrator import FeedbackLaw
from .geometry import box_features


def forearm_shell_points(model, depths):
    """按 profile 深度，从 link4 的 -Y 侧求与前臂碰撞壳首交的局部坐标（m）。"""
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    unique, inverse = np.unique(depths.detach().cpu().numpy(), return_inverse=True)
    points = np.zeros((len(unique), 2, 3))
    for j, side in enumerate(("l", "r")):
        link = model.body(f"{side}_link4").id
        origin = data.xpos[link]
        rotation = data.xmat[link].reshape(3, 3)
        direction = rotation[:, 1].copy()
        prefix = f"contact_{side}_RML63-B-D435_bottom"
        hulls = [i for i in range(model.ngeom) if model.geom(i).name.startswith(prefix)]
        if not hulls:
            raise ValueError(f"Missing {side} D435 forearm collision hulls")
        # The enclosing spheres bound all shells in the link frame.
        outside = max(np.linalg.norm(data.geom_xpos[g] - origin) + model.geom_rbound[g]
                      for g in hulls) + .001
        for i, depth in enumerate(unique):
            start = origin - outside * direction - float(depth) * rotation[:, 2]
            hits = (mujoco.mj_rayMesh(model, data, g, start, direction) for g in hulls)
            distance = min((d for d in hits if d >= 0), default=None)
            if distance is None:
                raise ValueError(f"Depth {depth:g} m misses the {side} forearm shell at link4 x=0")
            points[i, j] = (0, distance - outside, -depth)
    return depths.new_tensor(points[inverse])


class ObservedKinematics:
    """由静态模型和流式观测重建机器人及箱体状态。"""

    def __init__(self, n, device, model, ready, limits):
        self.yaw = torch.zeros(n, device=device)
        self.primitives = False
        self.links = []
        self.rotations = []
        # 前两节为胸身和肩座，之后是六个绕局部 +Z 轴旋转的关节。
        for names in (
            ["body_base_link"] * 2,
            ["l_base_link", "r_base_link"],
            *[[s + "_link" + str(j) for s in "lr"] for j in range(1, 7)],
        ):
            ids = [model.body(name).id for name in names]
            xyz = model.body_pos[ids].copy()
            matrices = []
            for i in ids:
                m = np.empty(9)
                mujoco.mju_quat2Mat(m, model.body_quat[i])
                matrices.append(m.reshape(3, 3))
            self.links.append(ready.new_tensor(xyz))
            self.rotations.append(ready.new_tensor(np.stack(matrices)))

    def reset(self, ids):
        self.yaw[ids] = 0

    def measure(self, cloud, proprio):
        """由点云、关节角和底盘惯导重建箱体、目标、关节轴和腕姿。"""
        features, centers, sizes, frames = box_features(
            cloud, poses=True, primitives=self.primitives
        )
        q = proprio[:, :12].reshape(-1, 2, 6)
        gravity = proprio[:, 30:33]
        self.yaw += 0.02 * (proprio[:, 27:30] * gravity).sum(1)
        yaw = self.yaw
        heading = box_rotation(yaw * 0, yaw * 0, yaw)
        R = box_rotation(
            torch.atan2(gravity[:, 1], gravity[:, 2]),
            torch.asin((-gravity[:, 0]).clamp(-1, 1)),
            yaw,
        )
        base = torch.zeros_like(gravity)
        # 高度原点可任意平移；固定的轮轴标称高度用于估计离地参考。
        base[:, 2] = 0.25
        pos = base[:, None]
        rot = R[:, None]
        joints = []
        axes = []
        for i, (xyz, mat) in enumerate(zip(self.links, self.rotations)):
            pos = pos + (rot @ xyz[None, :, :, None]).squeeze(-1)
            rot = rot @ mat
            if i >= 2:
                angle = q[:, :, i - 2].reshape(-1)
                rot = rot @ box_rotation(0 * angle, 0 * angle, angle).reshape(
                    -1, 2, 3, 3
                )
                if i == 5:  # link4 carries the rigid forearm shell.
                    self.forearm_rotation = rot
                joints.append(pos)
                axes.append(rot[:, :, :, -1])
        world = centers @ heading.transpose(1, 2) + base[:, None]
        world_R = heading[:, None] @ frames
        return features, (
            q,
            base,
            R,
            world[:, 0],
            world_R[:, 0],
            world[:, 1],
            world_R[:, 1],
            sizes[:, 0],
            torch.stack(joints, dim=2),
            torch.stack(axes, dim=2),
            rot,
        )


class ObservedFeedback(ObservedKinematics):
    """基于观测建立供残差 PPO 使用的几何反馈参照。"""

    def __init__(self, n, device, model, ready, limits):
        super().__init__(n, device, model, ready, limits)
        self.law = FeedbackLaw(n, device, ready, limits)

    def reset(self, ids):
        super().reset(ids)
        self.law.reset(ids)

    def observe(self, cloud, proprio):
        """用当前观测生成几何反馈参照。"""
        features, state = self.measure(cloud, proprio)
        return features, self.law.command(*state)
