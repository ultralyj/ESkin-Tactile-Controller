"""按实际碰撞几何区分箱子的盔甲支撑、腕端支撑和其他外力。"""

import numpy as np
import warp as wp

GROUPS = (
    "left_forearm",
    "right_forearm",
    "left_upper",
    "right_upper",
    "torso_armor",
    "wrist_end",
    "bare_robot",
    "chassis",
    "ground",
)


def surface_groups(model):
    """返回各碰撞几何的载荷分组，裸连杆与其外壳使用不同编号。"""
    groups = []
    for i, body_id in enumerate(model.geom_bodyid):
        geom = model.geom(i).name or ""
        body = model.body(int(body_id)).name
        group = 6
        if geom.startswith(("l_armor_forearm_", "r_armor_forearm_")):
            group = int(geom.startswith("r_"))
        elif geom.startswith(("l_armor_upper_", "r_armor_upper_")):
            group = 2 + int(geom.startswith("r_"))
        elif geom.startswith("armor_torso_"):
            group = 4
        elif body in (
            "l_link5",
            "l_link6",
            "r_link5",
            "r_link6",
            "l_camera_link",
            "r_camera_link",
        ):
            group = 5
        elif body == "base_link" or body.startswith("link_") and "wheel" in body:
            group = 7
        elif body == "world":
            group = 8
        groups.append(group)
    return np.asarray(groups, dtype=np.int32)


@wp.kernel
def accumulate_loads(
    count: wp.array[int],
    pair: wp.array[wp.vec2i],
    world: wp.array[int],
    frame: wp.array[wp.mat33],
    dimension: wp.array[int],
    address: wp.array2d[int],
    force: wp.array2d[float],
    groups: wp.array[int],
    carton: int,
    dt: float,
    impulses: wp.array3d[float],
):
    i = wp.tid()
    if i >= count[0]:
        return
    a, b = pair[i][0], pair[i][1]
    if a != carton and b != carton:
        return
    w, row = world[i], address[i, 0]
    if row < 0 or force[w, row] <= 0.001:
        return
    other = a
    sign = float(1.0)
    if a == carton:
        other = b
        sign = -1.0
    g = groups[other]
    vertical = force[w, row] * frame[i][0, 2]
    if dimension[i] >= 3:
        for axis in range(1, 3):
            k = address[i, axis]
            if k >= 0:
                vertical += force[w, k] * frame[i][axis, 2]
    wp.atomic_add(impulses, w, g, 0, dt * force[w, row])
    wp.atomic_add(impulses, w, g, 1, dt * sign * vertical)


class ArmorLoads:
    """在每个 2 ms 子步累加各表面法向冲量与施加到箱体的世界系竖直冲量（N·s）。"""

    def __init__(self, physics):
        self.p = physics
        groups = surface_groups(physics.host)
        self.groups = wp.array(groups, dtype=int)
        self.arm_roles = wp.array(
            np.choose(groups, [1, 2, 1, 2, 0, 0, 0, 0, 0]).astype(np.int32)
        )
        self.impulses = wp.zeros((physics.n, len(GROUPS), 2), dtype=float)
        self.tensor = wp.to_torch(self.impulses)

    def substep(self):
        """读取椭圆摩擦锥求解后的法向力和切向力，保留子步内的瞬时腕端载荷。"""
        p = self.p
        c = p.d.contact
        wp.launch(
            accumulate_loads,
            len(c.geom),
            [
                p.d.nacon,
                c.geom,
                c.worldid,
                c.frame,
                c.dim,
                c.efc_address,
                p.d.efc.force,
                self.groups,
                p.geom,
                float(p.host.opt.timestep),
                self.impulses,
            ],
        )


def summarize(load, area, airborne, clean_carry, weight):
    """复算单回合空中载荷来源与严格盔甲搬运，load 为 [T,9,2] 的 N·s。"""
    airborne = np.asarray(airborne, dtype=bool)
    normal, vertical = load[airborne].sum(0).T
    bilateral = (load[:, 0, 0] + load[:, 2, 0] > 2e-5) & (
        load[:, 1, 0] + load[:, 3, 0] > 2e-5
    )
    duty = float(bilateral[airborne].mean()) if airborne.any() else 0.0
    tip = bool((load[:, 5, 0] > 0).any())
    share = float(normal[:5].sum() / max(1e-12, normal[:8].sum()))
    support = float(vertical[:5].sum() / max(1e-12, airborne.sum() * 0.02 * weight))
    return dict(
        endpoint_loaded=tip,
        armor_bilateral_fraction=duty,
        armor_normal_share=share,
        armor_vertical_weight_fraction=support,
        armor_area_cm2=float(area[airborne].mean()) if airborne.any() else 0.0,
        armor_carry=bool(
            clean_carry and not tip and duty >= 0.9 and share >= 0.9 and support >= 0.8
        ),
    )
