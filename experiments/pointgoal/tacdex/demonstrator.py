"""双臂抱箱动作参考，用于测量可行性及采集演示。"""

import math
import torch
from tacdex.cloud import box_rotation


def wrap(x):
    return torch.atan2(x.sin(), x.cos())


class Expert:
    def __init__(self, e):
        self.e = e
        p = e.p
        self.bids = torch.tensor(
            [[p.host.body(f"{s}_link{i}").id for i in range(1, 7)] for s in "lr"],
            device=e.device,
        )
        self.law = FeedbackLaw(e.num_envs, e.device, e.ready, p.limits)

    def action(self):
        """以可访问真值的仿真示教器产生训练标签。"""
        e = self.e
        p = e.p
        return self.law.command(
            p.q[:, p.arm_q].reshape(-1, 2, 6),
            p.pos[:, p.base],
            p.rot[:, p.base],
            p.pos[:, p.box],
            p.rot[:, p.box],
            e.goal,
            e.goal_rot,
            e.size,
            p.pos[:, self.bids],
            p.rot[:, self.bids, :, -1],
            p.rot[:, self.bids[:, 5]],
        )


class FeedbackLaw:
    """双腕的闭环几何参照；允许用真实观测重建的位姿或示教真值驱动。"""

    def __init__(self, n, device, ready, limits, raised_approach=False):
        self.raised_approach = raised_approach
        self.ready, self.limits = ready, limits
        self.ids = torch.arange(n, device=device)
        self.mode = torch.zeros(n, dtype=torch.long, device=device)
        self.tick = self.mode.clone()
        self.grasp_center = torch.zeros(n, 3, device=device)
        self.grasp_offset = torch.zeros(n, 3, device=device)
        self.integral = torch.zeros(n, 3, device=device)
        self.ang_integral = torch.zeros(n, 3, device=device)
        self.hand_ref = torch.eye(3, device=device).repeat(n, 2, 1, 1)
        self.heading = torch.zeros_like(self.tick).float()
        self.yaw0 = self.heading.clone()
        self.clip = lambda x: x.clamp(-1.0, 1.0)

    def reset(self, ids):
        for t in (
            self.mode,
            self.tick,
            self.grasp_center,
            self.grasp_offset,
            self.integral,
            self.ang_integral,
            self.heading,
            self.yaw0,
        ):
            t[ids] = 0
        self.hand_ref[ids] = torch.eye(3, device=self.mode.device)

    def command(
        self,
        q,
        base,
        R,
        obj,
        objrot,
        desired_pos,
        desired_rot,
        size,
        links,
        axes,
        tipR,
        task_labels=False,
    ):
        """按估计状态生成 12 个绝对关节角与两路底盘速度的归一化参照。"""
        ix = self.ids
        yaw = torch.atan2(R[:, 1, 0], R[:, 0, 0])
        frame = box_rotation(0 * yaw, 0 * yaw, yaw)

        def local(x):
            return ((x - base)[:, None] @ frame).squeeze(1)

        box = local(obj)
        box[:, 2] += base[:, 2]
        goal = local(desired_pos)
        goal[:, 2] += base[:, 2]
        relrot = frame.transpose(1, 2) @ objrot
        sel = relrot[:, 0, :2].abs().argmax(1)
        axis = relrot[ix, :, sel] * relrot[ix, 0, sel].sign()[:, None]
        off = axis * size[ix, sel, None] / 2
        # 从任意方向张开双臂接近；到位后暂时固定腕夹持坐标，避免追逐滑落的箱子。
        dock = (
            (self.mode == 0)
            & (box[:, 0].abs() < 0.055)
            & ((box[:, 1] + 0.52).abs() < 0.05)
        )
        self.grasp_center[dock] = box[dock]
        self.grasp_offset[dock] = off[dock]
        self.heading[dock] = yaw[dock]
        byaw = torch.atan2(objrot[:, 1, 0], objrot[:, 0, 0])
        self.yaw0[dock] = byaw[dock]
        self.mode[dock] = 1
        self.tick[dock] = 0
        bearing = torch.atan2(box[:, 0], -box[:, 1])
        radius = box[:, :2].norm(dim=1)
        v = self.clip(4 * (radius - 0.52)) * torch.clamp(1 - 1.7 * bearing.abs(), 0, 1)
        w = self.clip(3 * bearing)
        v = torch.where(self.mode == 0, v, 0.0)
        w = torch.where(self.mode == 0, w, 0.0)
        cen = self.grasp_center.clone()
        cen[:, 2] += 0.16
        cen[:, 0] = torch.where(self.mode > 0, cen[:, 0], 0.0)
        cen[:, 1] = torch.where(self.mode > 0, cen[:, 1], -0.50)
        cen[:, 2] = torch.where(self.mode > 0, cen[:, 2], box[:, 2] + 0.16)
        if self.raised_approach:
            # 转向和进场时，腕先越过箱顶，避免勾走尚未夹住的箱子。
            raised = box[:, 2] + size[:, 2] / 2 + 0.14
            lower = ((self.tick.float() - 3) / 34).clamp(0, 1) * (self.mode > 0)
            cen[:, 2] = raised + (cen[:, 2] - raised) * lower
        off = torch.where(self.mode[:, None] > 0, self.grasp_offset, off)
        tick = self.tick - (25 if self.raised_approach else 0)
        frac = ((tick.float() - 15) / 45).clamp(0, 1) * (self.mode > 0)
        delta = 0.135 * (1 - frac) - 0.054 * frac
        # 控制两侧面法线方向的指令压入量，从真实接触产生法向力。
        offset = (
            off + off / off.norm(dim=1, keepdim=True).clamp_min(0.01) * delta[:, None]
        )
        offset = torch.where(
            (self.mode == 0)[:, None],
            torch.stack((0.47 + 0 * yaw, 0 * yaw, 0 * yaw), 1),
            offset,
        )
        lift = ((tick.float() - 70) / 50).clamp(0, 1) * (self.mode > 0)
        land = desired_pos[:, 2] - 0.5 * size[:, 2]
        cen[:, 2] += lift * land.clamp(0.12, 0.35)
        carry = (self.mode > 0) & (tick >= 120)
        # 稳定搬运时，先把差速底盘开到目标驻车点，再原地调整目标航向。
        gyaw = torch.atan2(desired_rot[:, 1, 0], desired_rot[:, 0, 0])
        dyaw = wrap(gyaw - self.yaw0)
        dyaw = 0.5 * torch.atan2((2 * dyaw).sin(), (2 * dyaw).cos())
        desired = self.heading + dyaw
        df = box_rotation(0 * yaw, 0 * yaw, desired)
        park = desired_pos[:, :2] - (
            df[:, :2, :2] @ self.grasp_center[:, :2, None]
        ).squeeze(-1)
        to_park = park - base[:, :2]
        dis = to_park.norm(dim=1)
        angle = wrap(torch.atan2(to_park[:, 1], to_park[:, 0]) + math.pi / 2 - yaw)
        reverse = angle.abs() > math.pi / 2
        steer = wrap(angle + reverse * math.pi)
        speed = (
            self.clip(dis * 4.0)
            * torch.cos(steer).clamp_min(0) ** 2
            * torch.where(reverse, -1.0, 1.0)
        )
        v = torch.where(carry & (dis > 0.015), speed, v)
        w = torch.where(
            carry,
            self.clip(3 * torch.where(dis > 0.035, steer, wrap(desired - yaw))),
            w,
        )
        # 用腕部小位移补偿夹持偏差及剩余水平误差。
        correction = goal - box
        corr = correction.clamp(-0.05, 0.05) * 0.5
        cen[:, :2] += torch.where((carry & (dis < 0.06))[:, None], corr[:, :2], 0.0)
        self.integral[:, 2] += torch.where(carry, 0.025 * correction[:, 2], 0.0)
        self.integral[:, :2] += torch.where(
            (carry & (dis < 0.08))[:, None], 0.035 * correction[:, :2], 0.0
        )
        self.integral.clamp_(-0.11, 0.13)
        cen += self.integral
        cen[:, 2] += torch.where(carry, 0.9 * correction[:, 2].clamp(-0.06, 0.06), 0.0)
        # 转动夹持轴，补偿载荷绕竖直轴的微滑。
        sym = q.new_tensor([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
        candidates = (desired_rot[:, None] * sym[None, :, None, :]) @ objrot[
            :, None
        ].transpose(-1, -2)
        E = candidates[ix, candidates.diagonal(dim1=-2, dim2=-1).sum(-1).argmax(1)]
        vec = (
            torch.stack(
                (
                    E[:, 2, 1] - E[:, 1, 2],
                    E[:, 0, 2] - E[:, 2, 0],
                    E[:, 1, 0] - E[:, 0, 1],
                ),
                1,
            )
            * 0.5
        )
        vec = (frame.transpose(1, 2) @ vec[:, :, None]).squeeze(-1)
        align = carry & (dis < 0.14)
        self.ang_integral += (0.020 * vec) * align[:, None]
        self.ang_integral.clamp_(-1.15, 1.15)
        # 旋转矢量按公共刚体转动同时作用于腕位置和腕朝向。
        omega = self.ang_integral + 0.85 * vec * align[:, None]
        if task_labels:
            # 保存旋转前的半腕距，学生用预测的旋转矢量自行恢复两腕姿态。
            self.tick += 1
            return torch.cat((cen, offset, omega, v[:, None], w[:, None]), 1)
        angle = omega.norm(dim=1).clamp_min(1e-8)
        x, y, z = (omega / angle[:, None]).unbind(1)
        zero = x * 0
        skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), 1).view(-1, 3, 3)
        turn = (
            torch.eye(3, device=q.device)
            + angle.sin()[:, None, None] * skew
            + (1 - angle.cos())[:, None, None] * (skew @ skew)
        )
        offset = (turn @ offset[:, :, None]).squeeze(-1)
        wrist = cen[:, None] + torch.stack((offset, -offset), 1)
        wrist[:, :, 2] -= base[:, None, 2]
        world = wrist @ frame.transpose(1, 2) + base[:, None]
        J = torch.cross(
            axes[:, :, :3], links[:, :, 5:6] - links[:, :, :3], dim=-1
        ).transpose(-1, -2)
        err = (world - links[:, :, 5])[:, :, :, None]
        dq = (
            J.transpose(-1, -2)
            @ torch.linalg.solve(
                J @ J.transpose(-1, -2) + torch.eye(3, device=q.device) * 0.0008, err
            )
        ).squeeze(-1)
        pos_target = torch.cat(
            (q[:, :, :3] + dq.clamp(-0.4, 0.4), torch.zeros_like(q[:, :, 3:])), 2
        )
        snap = (self.mode > 0) & (tick == 65)
        self.hand_ref[snap] = (frame.transpose(1, 2)[:, None] @ tipR)[snap]
        desired_R = (frame @ turn)[:, None] @ self.hand_ref
        er = desired_R @ tipR.transpose(-1, -2)
        ang = (
            torch.stack(
                (
                    er[:, :, 2, 1] - er[:, :, 1, 2],
                    er[:, :, 0, 2] - er[:, :, 2, 0],
                    er[:, :, 1, 0] - er[:, :, 0, 1],
                ),
                2,
            )
            * 0.5
        )
        lin = torch.cross(axes, links[:, :, 5:6] - links, dim=-1).transpose(-1, -2)
        full = torch.cat((lin, 0.14 * axes.transpose(-1, -2)), 2)
        res = torch.cat((err.squeeze(-1), 0.14 * ang), 2).unsqueeze(-1)
        delta = (
            full.transpose(-1, -2)
            @ torch.linalg.solve(
                full @ full.transpose(-1, -2) + 0.0008 * torch.eye(6, device=q.device),
                res,
            )
        ).squeeze(-1)
        target = torch.where(
            ((self.mode > 0) & (tick >= 66))[:, None, None],
            q + delta.clamp(-0.4, 0.4),
            pos_target,
        ).flatten(1)
        a = target - self.ready
        self.tick += 1
        return torch.cat(
            (
                a
                / torch.where(
                    a >= 0,
                    self.limits[:, 1] - self.ready,
                    self.ready - self.limits[:, 0],
                ),
                v[:, None],
                w[:, None],
            ),
            1,
        ).clamp(-1, 1)
