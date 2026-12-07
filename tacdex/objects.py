"""刚体外形、表面点和随机动力学共用的米制尺寸约定。"""

import math
from functools import lru_cache

import torch
from .cloud import surface, transform, errors


from .model import DIMENSIONS
from .crate import hull

KINDS = ("box", "cylinder", "sphere", "beveled_crate")
ROUND_KINDS = ("cylinder", "sphere")


def dimensions(kind, u):
    """将 [B,3] 均匀样本映射到完整外尺寸 [B,3]（m），保留回转对称。"""
    scale = 0.90 + 0.20 * u
    if kind == "sphere":
        scale = scale[:, :1].expand(-1, 3)
    elif kind == "cylinder":
        scale = scale[:, [0, 0, 2]]
    elif kind == "beveled_crate":
        scale = torch.ones_like(u)
    return scale * scale.new_tensor(DIMENSIONS[kind])


@lru_cache(maxsize=8)
def crate_geometry(device, dtype):
    vertices, faces, unit_inertia = hull()
    vertices = torch.as_tensor(vertices, device=device, dtype=dtype)
    triangles = vertices[torch.as_tensor(faces, device=device)]
    weighted_area = torch.linalg.cross(
        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    ).norm(dim=1)
    cdf = torch.cumsum(weighted_area / weighted_area.sum(), dim=0)
    return (
        vertices,
        triangles,
        cdf,
        torch.as_tensor(unit_inertia, device=device, dtype=dtype),
    )


def sample_surface(kind, size, count=128, generator=None):
    """面积均匀采样物体系表面，返回 [B,count,3]，单位 m。"""
    if kind == "box":
        return surface(size, count, generator)
    u = torch.rand(len(size), count, 3, device=size.device, generator=generator)
    if kind == "beveled_crate":
        _, triangles, cdf, _ = crate_geometry(size.device, size.dtype)
        face = torch.searchsorted(cdf, u[:, :, 0].contiguous()).clamp_max(len(cdf) - 1)
        a, b, c = triangles[face].unbind(2)
        root = u[:, :, 1:2].sqrt()
        wedge = u[:, :, 2:3]
        return (1 - root) * a + root * ((1 - wedge) * b + wedge * c)
    theta = 2 * math.pi * u[:, :, 0]
    z = 2 * u[:, :, 1] - 1
    r = size[:, :1] / 2
    if kind == "sphere":
        radial = r * (1 - z.square()).clamp_min(0).sqrt()
        z = r * z
    else:
        height = size[:, 2:3]
        cap = u[:, :, 2] < r / (r + height)
        radial = torch.where(cap, r * u[:, :, 1].sqrt(), r)
        z = torch.where(
            cap,
            torch.where(u[:, :, 2] < 0.5 * r / (r + height), -0.5, 0.5) * height,
            0.5 * height * z,
        )
    return torch.stack((radial * theta.cos(), radial * theta.sin(), z), -1)


def crate_scoring_points(size, generator):
    """生成共享的 [B,128,3] 私有评分点，保留箱体三个主轴半圈对称。"""
    signs = size.new_tensor([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
    part = sample_surface("beveled_crate", size, 32, generator)
    return (part[:, :, None] * signs).flatten(1, 2)


def support_height(kind, size, rot):
    """计算物体中心至最低点的竖直距离 [B]，单位 m。"""
    if kind == "box":
        return (rot[:, 2].abs() * size / 2).sum(1)
    if kind == "beveled_crate":
        v, _, _, _ = crate_geometry(size.device, size.dtype)
        return (rot[:, 2] @ v.T).amax(1)
    if kind == "sphere":
        return size[:, 0] / 2
    axis = rot[:, 2, 2]
    return (size[:, 0] * rot[:, 2, :2].norm(dim=1) + size[:, 2] * axis.abs()) / 2


def symmetric_score(kind, template, current, rot, goal, goal_rot, d0):
    """为回转体选择几何等价的目标方位，用相同评分点计算双向点距。"""
    if kind == "sphere":
        goal_rot = rot
    else:
        a, b = rot[:, :, 2], goal_rot[:, :, 2]
        b = torch.where((a * b).sum(1, keepdim=True) < 0, -b, b)
        x, y, z = torch.linalg.cross(a, b).unbind(1)
        zero = torch.zeros_like(x)
        k = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), 1).reshape(-1, 3, 3)
        match = (
            torch.eye(3, device=rot.device)
            + k
            + (k @ k) / (1 + (a * b).sum(1))[:, None, None]
        )
        goal_rot = match @ rot
    return errors(
        transform(template, current, rot), transform(template, goal, goal_rot), d0
    )


def inertia(kind, size, mass):
    """返回均质刚体质心主惯量 [B,3]，单位 kg·m²。"""
    if kind == "beveled_crate":
        _, _, _, unit_inertia = crate_geometry(size.device, size.dtype)
        return mass[:, None] * unit_inertia
    r2 = (size[:, 0] / 2).square()
    if kind == "sphere":
        return (0.4 * mass * r2)[:, None].expand(-1, 3)
    if kind == "cylinder":
        perp = mass * (3 * r2 + size[:, 2].square()) / 12
        return torch.stack((perp, perp, 0.5 * mass * r2), 1)
    return mass[:, None] * (size.square().sum(1, keepdim=True) - size.square()) / 12


def quaternion(roll, pitch, yaw):
    """把世界系 Z-Y-X 欧拉角 [B]（rad）变成 MuJoCo 的 wxyz 四元数。"""
    a, b, c = roll / 2, pitch / 2, yaw / 2
    ca, cb, cc = a.cos(), b.cos(), c.cos()
    sa, sb, sc = a.sin(), b.sin(), c.sin()
    return torch.stack(
        (
            ca * cb * cc + sa * sb * sc,
            sa * cb * cc - ca * sb * sc,
            ca * sb * cc + sa * cb * sc,
            ca * cb * sc - sa * sb * cc,
        ),
        1,
    )


def recover_round(points, size, kind):
    """由外部世界系 [B,128,3] 目标云恢复中心和对称轴，并核对外形与米制尺寸。"""
    from .geometry import box_features

    pair = torch.cat((points, torch.zeros_like(points)), 2)[:, None].expand(
        -1, 2, -1, -1
    )
    _, center, fitted, frame = box_features(pair, poses=True, primitives=True)
    c, R = center[:, 0], frame[:, 0]
    local = (points - c[:, None]) @ R
    r = size[:, :1] / 2
    if kind == "sphere":
        residual = (local.norm(dim=2) - r).abs()
    else:
        radial = local[:, :, :2].norm(dim=2) - r
        axial = local[:, :, 2].abs() - size[:, 2:3] / 2
        residual = torch.maximum(radial, axial).abs()
    if not torch.allclose(fitted[:, 0], size, atol=0.001) or (residual > 0.001).any():
        raise ValueError("目标点云与回合物体的外形或尺寸不匹配")
    return c, R


def resting_sphere_orientation(offset):
    """将球体的偏心质心转向下方，返回 [B,4] 的 wxyz 四元数。"""
    direction = torch.nn.functional.normalize(offset, dim=1)
    x, y, z = direction.unbind(1)
    orientation = torch.stack((1 - z, -y, x, torch.zeros_like(z)), 1)
    opposite = orientation.norm(dim=1, keepdim=True) < 1e-7
    return torch.where(
        opposite,
        orientation.new_tensor([0, 1, 0, 0]),
        torch.nn.functional.normalize(orientation, dim=1),
    )
