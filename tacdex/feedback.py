"""仅依赖流式点云、本体感知和机器人静态几何的搬运参照。"""

import mujoco
import numpy as np
import torch
from .cloud import box_rotation
from .demonstrator import FeedbackLaw
from .geometry import box_features


class ObservedFeedback:
    """为残差 PPO 计算几何参照，不接受箱体真值、接触或仿真数据对象。"""

    def __init__(self, n, device, model, ready, limits):
        self.law = FeedbackLaw(n, device, ready, limits)
        self.yaw = torch.zeros(n, device=device)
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
        self.law.reset(ids)

    def observe(self, cloud, proprio):
        """由观测重建长方体与手腕，再为该控制步生成参照。"""
        features, centers, sizes, frames = box_features(cloud, poses=True)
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
                joints.append(pos)
                axes.append(rot[:, :, :, -1])
        world = centers @ heading.transpose(1, 2) + base[:, None]
        world_R = heading[:, None] @ frames
        ref = self.law.command(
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
        return features, ref
