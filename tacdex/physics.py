"""RML63 单卡批量动力学；张量与 Warp 共用 CUDA stream。"""

import math

import mujoco
import mujoco_warp as mjw
import torch
import warp as wp

from .model import ARMS, RADIUS, TRACK, build_model, PEDESTAL_HALF_HEIGHT


@wp.kernel
def _servo(target: wp.array2d[float], ctrl: wp.array2d[float], rate: wp.array2d[float]):
    world, arm = wp.tid()
    idx = arm + 2
    delta = rate[world, arm] * 0.002
    ctrl[world, idx] += wp.clamp(target[world, arm] - ctrl[world, idx], -delta, delta)


@wp.kernel
def _track_overflow(overflow: wp.array[int], history: wp.array[int]):
    i = wp.tid()
    history[i] = history[i] | overflow[i]


class Physics:
    """管理独立的刚体世界、箱体物性和 2 ms 子步。"""

    def __init__(
        self,
        n,
        device="cuda:0",
        monitor_contacts=False,
        kind="box",
        randomize=False,
        pedestal=False,
        offset_mass=False,
        ground_randomize=False,
    ):
        wp.init()
        wp.set_device(device)
        self.wp_stream = wp.Stream(device)
        self.torch_stream = wp.stream_to_torch(self.wp_stream)
        self.torch_stream.wait_stream(torch.cuda.current_stream(device))
        torch.cuda.set_stream(self.torch_stream)
        wp.set_stream(self.wp_stream)
        self.device, self.n = device, n
        self.kind = kind
        m, rates = build_model(
            kind=kind,
            randomize=randomize,
            pedestal=pedestal,
            offset_mass=offset_mass,
            ground_randomize=ground_randomize,
        )
        m.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_MULTICCD)
        self.host = m
        self.box, self.geom = m.body("box").id, m.geom("carton").id
        self.base = m.body("base_link").id
        self.floor = m.geom("floor").id
        self.arm_q = [int(m.joint(k).qposadr[0]) for k in ARMS]
        self.arm_v = [int(m.joint(k).dofadr[0]) for k in ARMS]
        assert [m.actuator(k).id for k in ARMS] == list(range(2, 14))
        self.limits = torch.as_tensor(
            m.actuator_ctrlrange[2:].copy(), device=device
        ).float()
        fields = (
            "body_mass",
            "body_inertia",
            "geom_size",
            "geom_aabb",
            "geom_rbound",
            "body_subtreemass",
            "body_invweight0",
            "dof_invweight0",
        )
        if randomize or ground_randomize:
            fields += ("geom_friction",)
        if offset_mass:
            fields += ("body_ipos",)
        self.pedestal_geom = m.geom("pickup_pedestal").id if pedestal else None

        self.m = mjw.put_model(m, batch_sizes=dict.fromkeys(fields, n))
        # 批量世界可共享接触池；单世界录像需独立容纳两臂同时夹持的峰值。
        contacts = 256 if n == 1 else 72
        constraints = 768 if n == 1 else 256
        self.d = mjw.make_data(
            m, nworld=n, nconmax=contacts, nccdmax=contacts, njmax=constraints
        )
        self.fields = {k: wp.to_torch(getattr(self.m, k)) for k in fields}
        self.q, self.v, self.ctrl = (
            wp.to_torch(getattr(self.d, k)) for k in ("qpos", "qvel", "ctrl")
        )
        self.pos, self.rot = wp.to_torch(self.d.xpos), wp.to_torch(self.d.xmat)
        self.q0 = torch.as_tensor(m.qpos0.copy(), device=device).float()
        self.targets = torch.zeros(n, 12, device=device)
        self.history = wp.zeros(n, dtype=int)
        self.history_t = wp.to_torch(self.history)
        rate = wp.array(rates[None].repeat(n, axis=0), dtype=float)
        self.rates = wp.to_torch(rate)
        self.nominal_rates = self.rates[0].clone()
        self.rate = rate
        self.wtargets = wp.from_torch(self.targets)

        self.armor = None
        self.grasp = None
        if monitor_contacts:
            from .grasp_contact import GraspContacts

            from .armor import ArmorLoads

            self.grasp = GraspContacts(self)
            self.armor = ArmorLoads(self)

        # 捕获同一个子步，十次重放期间每步都更新限速位置指令。
        def substep():
            wp.launch(_servo, (n, 12), [self.wtargets, self.d.ctrl, rate])
            mjw.step(self.m, self.d)
            if self.grasp is not None:
                self.grasp.substep()
                self.armor.substep()
            wp.launch(_track_overflow, n, [self.d.overflow, self.history])

        substep()
        wp.synchronize()
        with wp.ScopedCapture() as capture:
            substep()
        self.graph = capture.graph
        self.reset(torch.arange(n, device=device))

    def reset(self, ids):
        """清除选中世界的求解器状态、关节状态和执行器指令。"""
        mask = torch.zeros(self.n, dtype=torch.bool, device=self.device)
        mask[ids] = True
        mjw.reset_data(self.m, self.d, wp.from_torch(mask))
        self.q[ids] = self.q0
        self.targets[ids] = self.q[ids][:, self.arm_q]
        self.ctrl[ids, 2:] = self.targets[ids]
        self.history_t[ids] = 0

    def resize(
        self, ids, size, mass_scale=1.0, friction=None, slew=1.0, center_of_mass=None
    ):
        """按箱体三边全长（m）更新各世界的碰撞边界、质量和惯量。"""
        from .objects import DIMENSIONS, inertia as principal_inertia

        mass = mass_scale * size.prod(1) / math.prod(DIMENSIONS[self.kind])
        inertia = principal_inertia(self.kind, size, mass)
        inv_rot = inertia.reciprocal().mean(1)
        f, b, g = self.fields, self.box, self.geom
        h = size / 2
        geom = h.clone()
        if self.kind == "cylinder":
            geom[:, 1] = h[:, 2]
            geom[:, 2] = 0
        elif self.kind == "sphere":
            geom[:, 1:] = 0
        if self.kind != "beveled_crate":
            f["geom_size"][ids, g] = geom
            f["geom_aabb"][ids, g, 1] = size / 2
            f["geom_rbound"][ids, g] = geom.norm(dim=1)
        if friction is not None:
            f["geom_friction"][ids, g] = friction
        self.rates[ids] = self.nominal_rates * slew
        f["body_mass"][ids, b] = mass
        f["body_inertia"][ids, b] = inertia
        f["body_subtreemass"][ids, b] = mass
        f["body_subtreemass"][ids, 0] = float(self.host.body_subtreemass[0]) - 1 + mass
        # 自由物体平移自由度的参考逆权重含偏心导致的转动耦合。
        inv_trans = mass.reciprocal()
        if "body_ipos" in f:
            f["body_ipos"][ids, b] = 0 if center_of_mass is None else center_of_mass
            if center_of_mass is not None:
                sq = center_of_mass.square()
                inv_trans = inv_trans + ((sq.sum(1, keepdim=True) - sq) / inertia).mean(
                    1
                )
        f["body_invweight0"][ids, b] = torch.stack((mass.reciprocal(), inv_rot), 1)
        f["dof_invweight0"][ids, -6:-3] = inv_trans[:, None]
        f["dof_invweight0"][ids, -3:] = inv_rot[:, None]

    def set_pedestal(self, ids, xy, top):
        """把刚体取物台布置到物体起点正下方，xy/top 的单位为 m。"""
        if self.pedestal_geom is None:
            return
        center = wp.to_torch(self.d.mocap_pos)
        center[ids, 0, :2] = xy
        center[ids, 0, 2] = top - PEDESTAL_HALF_HEIGHT

    def refresh(self):
        """使身体位姿与积分后的关节坐标或刚重置的坐标一致。"""
        mjw.kinematics(self.m, self.d)

    def command(self, arm, forward, yaw):
        """设置双臂绝对角（rad）和底盘前向/偏航速度（m/s、rad/s）。"""
        self.targets.copy_(arm)
        left, right = (
            -(forward - yaw * TRACK / 2) / RADIUS,
            (forward + yaw * TRACK / 2) / RADIUS,
        )
        divisor = (torch.maximum(left.abs(), right.abs()) / 10).clamp_min(1)
        self.ctrl[:, 0] = right / divisor
        self.ctrl[:, 1] = left / divisor

    def advance(self, substeps=10):
        """推进指定个数的 2 ms 物理子步。"""
        if self.grasp is not None:
            self.grasp.hit.zero_()
            self.armor.impulses.zero_()
        for _ in range(substeps):
            wp.capture_launch(self.graph)
        self.refresh()
