"""从独立采样的箱面点估计有序边长与无符号轴方向，用于首版长方体策略。"""

import torch


def fit_round(points, major):
    """拟合球或圆柱的无噪声表面点 [B,N,3]；major 为候选盖面法向。"""
    mean = points.mean(1)
    pts = points - mean[:, None]

    def circle(coords, mask):
        # 由 2 p·c + b = |p|² 拟合中心。中心化坐标改善小半径物体的条件数。
        design = torch.cat((2 * coords, torch.ones_like(coords[:, :, :1])), 2)
        at = (design * mask[:, :, None]).transpose(1, 2)
        gram = at @ design
        fit = torch.linalg.solve(
            gram + 1e-7 * torch.eye(gram.shape[1], device=pts.device),
            at @ coords.square().sum(2, keepdim=True),
        )
        center = fit[:, :-1, 0]
        return center, (fit[:, -1, 0] + center.square().sum(1)).clamp_min(1e-12).sqrt()

    ones = torch.ones_like(pts[:, :, 0])
    sc, sr = circle(pts, ones)
    sphere = ((pts - sc[:, None]).norm(dim=2) - sr[:, None]).abs().amax(1) < 0.0003
    z = major * torch.where(major[:, 2:] >= 0, 1, -1)
    basis = torch.where(
        z[:, :1].abs() < 0.85, z.new_tensor([1, 0, 0]), z.new_tensor([0, 1, 0])
    )
    x = torch.nn.functional.normalize(
        basis - (basis * z).sum(1, keepdim=True) * z, dim=1
    )
    frame = torch.stack((x, torch.linalg.cross(z, x), z), 2)
    local = pts @ frame
    h = local[:, :, 2]
    lo, hi = h.amin(1), h.amax(1)
    wall = (h > lo[:, None] + 0.00025) & (h < hi[:, None] - 0.00025)
    cc, cr = circle(local[:, :, :2], wall)
    rr = (local[:, :, :2] - cc[:, None]).norm(dim=2)
    cylinder = (
        (((rr - cr[:, None]).abs() * wall).amax(1) < 0.00035)
        & (wall.sum(1) > 12)
        & ((~wall).sum(1) > 5)
    )
    center = (frame @ torch.cat((cc, (hi + lo)[:, None] / 2), 1).unsqueeze(2)).squeeze(
        2
    )
    center = torch.where(sphere[:, None], sc, center) + mean
    size = torch.where(
        sphere[:, None], 2 * sr[:, None], torch.stack((2 * cr, 2 * cr, hi - lo), 1)
    )
    frame = torch.where(sphere[:, None, None], torch.eye(3, device=pts.device), frame)
    return sphere | cylinder, center, size, frame


def box_features(cloud, poses=False, primitives=False):
    """从 [B,2,128,6] 点及其最近邻对数位移生成策略特征，不读取物体真值。"""
    pts = cloud[..., :3].flatten(0, 1).contiguous()
    local = pts - pts.mean(1, keepdim=True)
    # 同一平面上的邻域提供法向候选；统计两支撑平面上的点数来排除跨棱邻域。
    neighbors = torch.cdist(local, local).topk(3, largest=False).indices[:, :, 1:]
    rows = torch.arange(len(pts), device=pts.device)[:, None]
    difference = local[rows[:, :, None], neighbors] - local[:, :, None]
    normals = torch.linalg.cross(difference[:, :, 0], difference[:, :, 1])
    normals = torch.nn.functional.normalize(normals, dim=-1, eps=1e-10)
    distances = local @ normals.transpose(1, 2)
    hi, lo = distances.amax(1, keepdim=True), distances.amin(1, keepdim=True)
    support = ((distances - lo < 0.00015) | (hi - distances < 0.00015)).sum(1)
    support = support.masked_fill((hi - lo).squeeze(1) < 0.05, -1)
    axis1 = normals[rows[:, 0], support.argmax(1)]
    dot = (normals * axis1[:, None]).sum(-1)
    axis2 = normals[rows[:, 0], support.masked_fill(dot.abs() > 0.01, -1).argmax(1)]
    axis2 = torch.nn.functional.normalize(
        axis2 - axis1 * (axis2 * axis1).sum(1, keepdim=True), dim=1
    )
    axis3 = torch.linalg.cross(axis1, axis2)
    axes = torch.stack((axis1, axis2, axis3), dim=1)
    coords = local @ axes.transpose(1, 2)
    high, low = coords.amax(1), coords.amin(1)
    center = ((high + low)[:, None] @ axes).squeeze(1) * 0.5 + pts.mean(1)
    lengths, order = (high - low).sort(dim=1)
    axes = axes.gather(1, order[:, :, None].expand(-1, -1, 3))
    # 每个轴与其自身的外积在半圈等价姿态下完全相同。
    tensors = axes[:, :, :, None] * axes[:, :, None, :]
    signature = tensors[:, :, [0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]].flatten(1)
    vec = cloud[..., 3:].flatten(0, 1)
    features = torch.cat(
        (center, lengths, signature, vec.mean(1), vec.amin(1), vec.amax(1)), 1
    ).reshape(len(cloud), -1)
    zaxis = axes[:, 2] * torch.where(axes[:, 2, 2:] >= 0, 1.0, -1.0)
    xaxis = axes[:, 1]
    frames = torch.stack((xaxis, torch.linalg.cross(zaxis, xaxis), zaxis), dim=2)
    size = lengths[:, [1, 0, 2]]
    if primitives:
        curved, center_r, size_r, rot_r = fit_round(pts, axis1)
        center = torch.where(curved[:, None], center_r, center)
        size = torch.where(curved[:, None], size_r, size)
        frames = torch.where(curved[:, None, None], rot_r, frames)
        features = features.reshape(-1, 33)
        axis = rot_r.transpose(1, 2)[:, [1, 0, 2]]
        outer = axis[:, :, :, None] * axis[:, :, None, :]
        sig = outer[:, :, [0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]].flatten(1)
        shape = torch.cat((center_r, size_r[:, [1, 0, 2]], sig, features[:, 24:]), 1)
        features = torch.where(curved[:, None], shape, features).reshape(len(cloud), -1)
    if not poses:
        return features
    return (
        features,
        center.reshape(-1, 2, 3),
        size.reshape(-1, 2, 3),
        frames.reshape(-1, 2, 3, 3),
    )


class GraspMemory:
    """用已观测的箱体中心和单调控制时钟保存接近时的几何参照。"""

    def __init__(self, n, device):
        self.arrival = torch.full((n,), -1, device=device, dtype=torch.long)
        self.anchor = torch.zeros(n, 24, device=device)

    def reset(self, ids):
        self.arrival[ids] = -1
        self.anchor[ids] = 0

    def observe(self, shape, step):
        current, goal = shape.chunk(2, dim=1)
        near = (current[:, 0].abs() < 0.055) & ((current[:, 1] + 0.52).abs() < 0.05)
        enter = (self.arrival < 0) & near
        self.arrival = torch.where(enter, step, self.arrival)
        self.anchor = torch.where(enter[:, None], current[:, :24], self.anchor)
        has = self.arrival >= 0
        ticks = (step - self.arrival).float() * has

        # 夹持时箱体系与底盘系的相对角由点云的中等长度边恢复，角度模半圈。
        def yaw(box):
            xx, yy, _, xy, _, _ = box[:, 12:18].unbind(1)
            return 0.5 * torch.atan2(2 * xy, xx - yy)

        diff = yaw(goal) - yaw(self.anchor)
        diff = 0.5 * torch.atan2((2 * diff).sin(), (2 * diff).cos())
        dx, dy = self.anchor[:, 0], self.anchor[:, 1]
        park = goal[:, :2] - torch.stack(
            (dx * diff.cos() - dy * diff.sin(), dx * diff.sin() + dy * diff.cos()), 1
        )
        bearing = torch.atan2(park[:, 0], -park[:, 1])
        clock = torch.stack(
            (
                has,
                ((ticks - 15) / 45).clamp(0, 1),
                ((ticks - 70) / 50).clamp(0, 1),
                ticks >= 120,
            ),
            1,
        )
        return torch.cat(
            (
                shape,
                self.anchor,
                clock,
                park,
                bearing.sin()[:, None],
                bearing.cos()[:, None],
                diff.cos()[:, None],
                diff.sin()[:, None],
            ),
            1,
        )
