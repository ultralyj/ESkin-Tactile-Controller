"""Phase 1 v1.0 · 仅供仿真 teacher 使用的当前状态。"""

from functools import lru_cache

import torch


PRIV_DIM = 21


@lru_cache(maxsize=8)
def _indices(device, bodies, dofs):
    """缓存每臂前四个关节的索引，避免每拍把索引从主机复制到 GPU。"""
    return tuple(torch.tensor(ids, device=device, dtype=torch.long) for ids in (bodies, dofs))


def _slip_z(env, linear_world, angular_world):
    """在两侧壳面控制点比较物体和前臂的刚体速度，向下相对滑动为负。"""
    p = env.p
    dofs = tuple(p.arm_v[:4] + p.arm_v[6:10])
    bodies = tuple(p.host.dof_bodyid[list(dofs)])
    links, joints = _indices(p.v.device, bodies, dofs)
    # RML63 每个铰链绕对应 link 原点的局部 +Z 旋转。
    origins = p.pos.index_select(1, links).reshape(-1, 2, 4, 3)
    axes = p.rot.index_select(1, links)[..., 2].reshape(-1, 2, 4, 3)
    rates = p.v.index_select(1, joints).reshape(-1, 2, 4, 1)
    pads = env.feedback.forearm_points(
        origins[:, :, 3], p.rot.index_select(1, links[3::4])
    )
    pad_from_box = pads - p.pos[:, p.box, None]
    # linear_world 已扣除底盘在物体中心处的刚体速度。
    box_at_pad = linear_world[:, None] + torch.linalg.cross(
        angular_world[:, None], pad_from_box
    )
    arm_at_pad = torch.linalg.cross(axes * rates, pads[:, :, None] - origins).sum(2)
    return box_at_pad[..., 2] - arm_at_pad[..., 2]


@torch.no_grad()
def privileged_features(env):
    """返回 BoxEnv 的 [B, 21] 特权张量，按左、右顺序排列各对前臂量。

    0:3 物体中心相对底盘原点的位置（m），3:9 物体旋转矩阵前两列逐列拼接。
    9:12 相对位置的时间导数（m/s），12:15 相对角速度（rad/s）。均在底盘系。
    15:17 世界 +Z 支撑力、17:19 法向力，均为上一拍平均力除以物体重力。
    19:21 壳面控制点的世界 +Z 相对速度（m/s），仅用作滑移代理。
    要求笛卡尔前臂甲配置和接触监测。调用不修改物理状态或控制器记忆。
    """
    p = env.p
    if p.armor is None or getattr(env.feedback, "forearm_local", None) is None:
        raise ValueError("privileged_features requires armor contact monitoring and forearm points")

    base_rot, object_rot = p.rot[:, p.base], p.rot[:, p.box]
    to_base = base_rot.transpose(1, 2)
    relative_rot = to_base @ object_rot
    offset = p.pos[:, p.box] - p.pos[:, p.base]
    # MuJoCo 自由关节的线速度在世界系，角速度在各自刚体系。
    omega_base = (base_rot @ p.v[:, 3:6, None]).squeeze(-1)
    omega_object = (object_rot @ p.v[:, -3:, None]).squeeze(-1)
    angular = omega_object - omega_base
    linear = p.v[:, -6:-3] - p.v[:, :3] - torch.linalg.cross(omega_base, offset)
    vectors = torch.stack((offset, linear, angular), dim=1) @ base_rot

    # Physics.advance 在下一拍清零冲量，自动重置的世界此时仍可能保留上一回合的值。
    impulses = p.armor.tensor[:, :2]
    impulses = torch.where(env.episode_length_buf[:, None, None] > 0, impulses, 0.0)
    dt_s = env.cfg["dt"] * env.cfg["decimation"]
    weight_n = p.fields["body_mass"][:, p.box] * abs(p.host.opt.gravity[2])
    loads = impulses / (dt_s * weight_n[:, None, None])
    slip = torch.where(impulses[..., 0] > 0.001 * dt_s, _slip_z(env, linear, angular), 0.0)
    return torch.cat(
        (
            vectors[:, 0],
            relative_rot[:, :, :2].transpose(1, 2).flatten(1),
            vectors[:, 1:].flatten(1),
            loads[..., 1],
            loads[..., 0],
            slip,
        ),
        dim=1,
    )
