"""RML63 单卡批量动力学；张量与 Warp 共用 CUDA stream。"""

import math

import mujoco
import mujoco_warp as mjw
import torch
import warp as wp

from .model import ARMS, RADIUS, TRACK, build_model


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
        self, n, device="cuda:0", monitor_contacts=False, kind="box", randomize=False,
        sensors=False,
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
        # v2.1 samples the existing force taxels without adding unused IR rays.
        m, rates = build_model(kind=kind, randomize=randomize,
                               sensors=sensors and sensors != "touch")
        m.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_MULTICCD)
        self.host = m
        self.box, self.geom = m.body("box").id, m.geom("carton").id
        self.base = m.body("base_link").id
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
        if randomize:
            fields += ("geom_friction",)
        self.m = mjw.put_model(m, batch_sizes=dict.fromkeys(fields, n))
        # 批量世界可共享接触池；单世界录像需独立容纳两臂同时夹持的峰值。
        contacts = 256 if n == 1 else 72
        constraints = 768 if n == 1 else 256
        self.d = mjw.make_data(
            m, nworld=n, nconmax=contacts, nccdmax=contacts, njmax=constraints
        )
        # The standalone MJCF puts scalar touch channels before optional rangefinders.
        self.touch_names = tuple(m.sensor(i).name for i in range(m.nsensor)
                                 if m.sensor_type[i] == mujoco.mjtSensor.mjSENS_TOUCH)
        self.touch_forces = wp.to_torch(self.d.sensordata)[:, :len(self.touch_names)]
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
        self.edge = None
        self.grasp = None
        self.skin = None
        if sensors:
            from .warp_skin import WarpSkin

            self.skin = WarpSkin(self)
        if monitor_contacts:
            from .grasp_contact import GraspContacts

            from .armor import ArmorLoads

            self.grasp = GraspContacts(self)
            self.armor = ArmorLoads(self)
            if self.kind == "box":
                from .edge import EdgeLoads

                self.edge = EdgeLoads(self)

        # 捕获同一个子步，十次重放期间每步都更新限速位置指令。
        def substep():
            wp.launch(_servo, (n, 12), [self.wtargets, self.d.ctrl, rate])
            mjw.step(self.m, self.d)
            if self.skin is not None:
                self.skin.substep()
            if self.grasp is not None:
                self.grasp.substep()
                self.armor.substep()
                if self.edge is not None:
                    self.edge.substep()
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
        if self.skin is not None:
            self.skin.reset(ids)
        if self.edge is not None:
            self.edge.tensor[ids] = 0

    def resize(self, ids, size, mass_scale=1.0, friction=None, slew=1.0):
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
        f["geom_size"][ids, g] = geom
        if friction is not None:
            f["geom_friction"][ids, g] = friction
        self.rates[ids] = self.nominal_rates * slew
        f["geom_aabb"][ids, g, 1] = size / 2
        f["geom_rbound"][ids, g] = geom.norm(dim=1)
        f["body_mass"][ids, b] = mass
        f["body_inertia"][ids, b] = inertia
        f["body_subtreemass"][ids, b] = mass
        f["body_subtreemass"][ids, 0] = float(self.host.body_subtreemass[0]) - 1 + mass
        # 箱子是质心位于原点的独立自由刚体，参考逆权重有解析解。
        f["body_invweight0"][ids, b] = torch.stack((1 / mass, inv_rot), 1)
        f["dof_invweight0"][ids, -6:-3] = 1 / mass[:, None]
        f["dof_invweight0"][ids, -3:] = inv_rot[:, None]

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
            if self.edge is not None:
                self.edge.sums.zero_()
        for _ in range(substeps):
            wp.capture_launch(self.graph)
        self.refresh()
