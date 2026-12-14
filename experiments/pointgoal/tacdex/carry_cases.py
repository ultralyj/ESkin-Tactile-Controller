"""Frozen ESkin evaluation splits shared by native and GPU runners."""

import math

import torch

from .cloud import box_rotation
from .model import NOMINAL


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
