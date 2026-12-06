"""箱体表面采样、无配对点云特征与几何评分。"""

import itertools

import numpy as np
import torch


def surface(size, count=128, generator=None):
    """按真实面积独立取样，返回箱体系坐标 [B, count, 3]，单位 m。"""
    b = len(size)
    u = torch.rand(b, count, 4, device=size.device, generator=generator)
    area = size.reciprocal()
    cdf = (area / area.sum(1, keepdim=True)).cumsum(1)
    axis = (u[:, :, 3:4] > cdf[:, None, :2]).sum(2, keepdim=True)
    pts = u[:, :, :3] - 0.5
    sign = torch.where(pts.gather(2, axis) >= 0.0, 0.5, -0.5)
    return pts.scatter(2, axis, sign) * size[:, None, :]


def score_template(size, generator=None):
    """生成每回合私有的 128 个评分点，绕任意主轴转半圈后点集相同。"""
    signs = size.new_tensor([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
    return (surface(size, 32, generator)[:, :, None] * signs).flatten(1, 2)


def transform(points, origin, rotation):
    """将箱体系点转换到世界系，rotation 的列为局部坐标轴。"""
    return torch.bmm(points, rotation.transpose(1, 2)) + origin[:, None]


def residuals(a, b):
    """计算两个无序点集的双向最近邻位移，各返回 [B, N, 3]。"""
    # 以共同原点平移，提高远离世界原点时 float32 最近邻的精度。
    origin = a[:, :1]
    distances = torch.cdist(a - origin, b - origin)
    ij, ji = distances.argmin(2), distances.argmin(1)
    return (
        b.gather(1, ij[..., None].expand(-1, -1, 3)) - a,
        a.gather(1, ji[..., None].expand(-1, -1, 3)) - b,
    )


def log_vectors(x, d0):
    """保留位移方向，将米尺度的长度映射为 log1p(r/d0)。"""
    norm = x.norm(dim=-1, keepdim=True)
    return x * (torch.log1p(norm / d0) / norm.clamp_min(1e-12))


def encode_pair(current, target, d0=0.02):
    """编码底盘偏航系两份 [B,128,3] 米制点云，返回坐标与对数最近邻位移。"""
    x, y = residuals(current, target)
    return torch.stack(
        (
            torch.cat((current, log_vectors(x, d0)), 2),
            torch.cat((target, log_vectors(y, d0)), 2),
        ),
        1,
    )


def errors(a, b, d0):
    """返回每个世界的原始双向均距（m）及平均对数误差。"""
    x, y = residuals(a, b)
    d = torch.cat((x.norm(dim=-1), y.norm(dim=-1)), 1)
    return d.mean(1), torch.log1p(d / d0).mean(1)


def box_rotation(roll, pitch, yaw):
    """构造世界系 Z-Y-X 旋转矩阵，欧拉角单位为 rad。"""
    a, b, c = roll.cos(), pitch.cos(), yaw.cos()
    x, y, z = roll.sin(), pitch.sin(), yaw.sin()
    return torch.stack(
        (
            c * b,
            c * y * x - z * a,
            c * y * a + z * x,
            z * b,
            z * y * x + c * a,
            z * y * a - c * x,
            -y,
            b * x,
            b * a,
        ),
        -1,
    ).reshape(-1, 3, 3)


def recover_box(points, size):
    """从无噪声目标箱面点恢复私有评分坐标系，允许长方体旋转对称性。

    Args:
        points: 世界系表面点 [128, 3]，单位 m。
        size: 当前箱子的三边全长 [3]，单位 m。

    Returns:
        箱体中心和右手旋转矩阵，列向量是三个箱体轴。
    """
    from scipy.spatial import ConvexHull

    if not np.isfinite(points).all():
        raise ValueError("目标点包含非有限值")
    normals = ConvexHull(points).equations[:, :3]
    proj = points @ normals.T
    support = ((proj.max(0) - proj < 3e-5) | (proj - proj.min(0) < 3e-5)).sum(0)
    axes = []
    for i in np.argsort(-support):
        n = normals[i]
        if support[i] >= 6 and all(abs(n @ prev) < 1e-3 for prev in axes):
            axes.append(n)
            if len(axes) == 3:
                break
    if len(axes) != 3:
        raise ValueError("目标点不足以确定三个正交箱面")
    candidates = [np.stack(order, axis=1) for order in itertools.permutations(axes)]
    r = min(candidates, key=lambda u: np.linalg.norm(np.ptp(points @ u, axis=0) - size))
    u, _, vt = np.linalg.svd(r)
    r = u @ vt
    if np.linalg.det(r) < 0:
        r[:, 2] *= -1
    local = points @ r
    if not np.allclose(np.ptp(local, axis=0), size, atol=0.001):
        raise ValueError("目标点云的箱体尺寸与本回合不一致")
    return ((local.max(0) + local.min(0)) / 2) @ r.T, r
