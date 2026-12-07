"""核对圆形物体的表面、连续对称性及随机化物理字段隔离。"""

import argparse
import math

import torch

from tacdex.cloud import box_rotation
from tacdex.objects import (
    dimensions,
    recover_round,
    sample_surface,
    support_height,
    symmetric_score,
)


def verify_geometry(device):
    """随机尺寸与完整三维旋转的闭环几何检验。"""
    rng = torch.Generator(device=device).manual_seed(42)
    u = torch.rand(32, 9, device=device, generator=rng)
    rot = box_rotation(*((u[:, 3:6] - 0.5) * 5).unbind(1))
    origin = u[:, 6:] * 3 - 1.5
    zero = torch.zeros_like(u[:, 0])
    symmetry = box_rotation(zero, zero, zero + 1.3)
    for kind in ("cylinder", "sphere"):
        size = dimensions(kind, u[:, :3])
        points = sample_surface(kind, size, generator=rng)
        cloud = points @ rot.transpose(1, 2) + origin[:, None]
        predicted, axes = recover_round(cloud, size, kind)
        torch.testing.assert_close(predicted, origin, atol=0.001, rtol=0)
        if kind == "cylinder":
            torch.testing.assert_close(
                (axes[:, :, 2] * rot[:, :, 2]).sum(1).abs(),
                torch.ones_like(zero),
                atol=0.001,
                rtol=0,
            )
        goal_rot = rot @ symmetry if kind == "cylinder" else symmetry
        err, _ = symmetric_score(kind, points, origin, rot, origin, goal_rot, 0.02)
        assert err.max() < 1e-6
        assert (support_height(kind, size, rot) > 0).all()
    print("32 个随机旋转的圆桶和球通过外部点云位姿恢复及对称评分")


def verify_physics():
    """独立世界中的质量、摩擦和限速可逐回合修改，实际推进无溢出。"""
    from tacdex.env import BoxEnv

    for kind in ("box", "cylinder", "sphere"):
        env = BoxEnv(16, kind=kind, randomize=True)
        p = env.p
        stay = env.ids[8:]
        fields = [p.fields["body_mass"], p.fields["geom_friction"], p.rates]
        before = [field[stay].clone() for field in fields]
        assert (p.fields["geom_friction"][:, p.geom, 0].diff().abs() > 1e-4).any()
        env.reset(env.ids[:8])
        assert (p.rates > 0).all() and p.rates.max().item() < math.pi
        for value, field in zip(before, fields):
            torch.testing.assert_close(field[stay], value, atol=0, rtol=0)
        for _ in range(100):
            env.step(env.previous * 0)
        assert not p.history_t.any() and torch.isfinite(p.q).all()
    print("三种实体共 48 个世界通过物理参数隔离和 100 个控制步")


def verify_crate_and_traction():
    """核对倒角网格、外部目标恢复及求解器实际采用的接地摩擦。"""
    import mujoco
    import numpy as np
    import warp as wp

    from tacdex.crate import hull
    from tacdex.env import BoxEnv

    vertices, triangles, unit_inertia = hull()
    asset = '<mesh name="crate" inertia="exact" vertex="{}" face="{}"/>'.format(
        " ".join(map(str, vertices.ravel())),
        " ".join(map(str, triangles.ravel())),
    )
    native = mujoco.MjModel.from_xml_string(
        "<mujoco><asset>" + asset + '</asset><worldbody><body name="crate">'
        '<freejoint/><geom type="mesh" mesh="crate" mass="1"/></body></worldbody></mujoco>'
    )
    np.testing.assert_allclose(
        np.sort(native.body_inertia[native.body("crate").id]),
        np.sort(unit_inertia),
        atol=1e-7,
        rtol=0,
    )
    env = BoxEnv(
        8,
        kind="beveled_crate",
        randomize=True,
        com_shift=0.08,
        ground_friction=(0.68, 1.19),
        monitor_contacts=True,
    )
    env.set_target(env.target_world.clone())
    assert env.p.host.geom_type[env.p.geom] == mujoco.mjtGeom.mjGEOM_MESH
    for _ in range(40):
        env.step(env.previous * 0)
    physics = env.p
    contacts = physics.d.contact
    count = int(wp.to_torch(physics.d.nacon)[0])
    pair = wp.to_torch(contacts.geom)[:count]
    hit_floor = (pair == physics.floor).any(1)
    assert (hit_floor & (pair == physics.geom).any(1)).any()
    world = wp.to_torch(contacts.worldid)[:count].long()
    friction = wp.to_torch(contacts.friction)[:count]
    ground_mu = physics.fields["geom_friction"][:, physics.floor, 0]
    torch.testing.assert_close(
        friction[hit_floor, :2],
        ground_mu[world[hit_floor], None].expand(-1, 2),
        atol=2e-6,
        rtol=0,
    )
    assert not physics.history_t.any()
    print("倒角网格的惯量、点云目标及 8 个世界的实际接地摩擦通过")


def verify_box_tilt_groups():
    """逐组确认几何目标确实倾斜了所标的角度，箱底净空计算使用倾后外形。"""
    from tacdex.env import BoxEnv
    from tacdex.evaluate_domains import tilt_scenarios

    angles = (0.0, 5.0, 10.0, 20.0, 30.0)
    env = BoxEnv(20, kind="box")
    (size, start, _, goal, rotation), group = tilt_scenarios(env, 177920, angles)
    degrees = torch.rad2deg(rotation[:, 2, 2].clamp(-1.0, 1.0).acos())
    torch.testing.assert_close(
        degrees, size.new_tensor(angles)[group], atol=2e-4, rtol=0
    )
    torch.testing.assert_close(start[:, 2], size[:, 2] / 2 + 0.0001)
    bottom = goal[:, 2] - support_height("box", size, rotation)
    assert (bottom >= 0.13999).all() and (bottom <= 0.28001).all()
    print("20 个箱体目标的倾角、直立起点及实际箱底净空通过")


def verify_offset_mass():
    """用原生 MuJoCo 核对自由刚体的偏心参考逆权重。"""
    import mujoco

    from tacdex.env import BoxEnv
    from tacdex.model import build_model

    for kind in ("box", "cylinder", "sphere"):
        env = BoxEnv(8, kind=kind, randomize=True, com_shift=0.08)
        physics = env.p
        assert physics.fields["body_ipos"][:, physics.box].abs().max() > 0
        native, _ = build_model(kind=kind, offset_mass=True)
        data = mujoco.MjData(native)
        for i in range(8):
            for key in ("body_mass", "body_inertia", "body_ipos"):
                getattr(native, key)[physics.box] = (
                    physics.fields[key][i, physics.box].cpu().numpy()
                )
            mujoco.mj_setConst(native, data)
            for key, index in (
                ("body_invweight0", physics.box),
                ("dof_invweight0", slice(-6, None)),
            ):
                expected = torch.from_numpy(getattr(native, key)[index]).float()
                torch.testing.assert_close(
                    physics.fields[key][i, index].cpu(), expected, atol=1e-5, rtol=2e-6
                )
        stay = physics.fields["body_ipos"][4:, physics.box].clone()
        env.reset(env.ids[:4])
        torch.testing.assert_close(
            physics.fields["body_ipos"][4:, physics.box], stay, atol=0, rtol=0
        )
        for _ in range(30):
            env.step(env.previous * 0)
        assert not physics.history_t.any()
    print("24 个偏心刚体与原生 MuJoCo 参考权重一致，局部重置不影响其他世界")


def verify_pedestal():
    """核对四个不同台面能支撑物体，台面外力归入环境支撑。"""
    from tacdex.armor import surface_groups
    from tacdex.env import BoxEnv
    from tacdex.evaluate_domains import scenarios

    env = BoxEnv(4, kind="sphere", pedestal=True, monitor_contacts=True, com_shift=0.08)
    cases, _ = scenarios(env, 78080)
    top = env.size.new_tensor([0.26, 0.30, 0.24, 0.21])
    cases[1][:, 2] += top
    env.reset(env.ids, (*cases, top))
    for _ in range(100):
        _, _, _, info = env.step(env.previous * 0)
    torch.testing.assert_close(info["metrics"]["height_m"], top, atol=0.002, rtol=0)
    assert (env.p.armor.tensor[:, 8, 1] > 0).all()
    assert (
        not (env.p.pos[:, env.p.box, :2] - cases[1][:, :2]).norm(dim=1).gt(0.002).any()
    )
    assert surface_groups(env.p.host)[env.p.host.geom("pickup_pedestal").id] == 8
    assert not env.p.history_t.any()
    print("四个独立取物台通过实际碰撞与载荷归类")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu", action="store_true")
    args = cli.parse_args()
    verify_geometry("cuda:0" if args.gpu else "cpu")
    if args.gpu:
        verify_physics()
        verify_pedestal()
        verify_offset_mass()
        verify_box_tilt_groups()
        verify_crate_and_traction()
