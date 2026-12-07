"""从真实碰撞记录监督箱体避碰和抓取覆盖，不进入策略观测。"""

import numpy as np
import warp as wp

from .crate import CRATE_SIZE, hull


def geom_roles(model):
    """返回各 geom 的接触角色，1/2 表示左右臂，3 表示底盘含车轮。"""
    roles = []
    for bid in model.geom_bodyid:
        name = model.body(int(bid)).name
        if name == "base_link" or name.startswith("link_") and "wheel" in name:
            roles.append(3)
        elif name in {f"l_link{i}" for i in range(1, 7)}:
            roles.append(1)
        elif name in {f"r_link{i}" for i in range(1, 7)}:
            roles.append(2)
        else:
            roles.append(0)
    return np.array(roles, dtype=np.int32)


@wp.kernel
def check_chassis(
    count: wp.array[int],
    pair: wp.array[wp.vec2i],
    world: wp.array[int],
    dist: wp.array[float],
    roles: wp.array[int],
    box_geom: int,
    hit: wp.array[int],
):
    i = wp.tid()
    if i < count[0] and dist[i] <= 0.0:
        a, b = pair[i][0], pair[i][1]
        if (a == box_geom and roles[b] == 3) or (b == box_geom and roles[a] == 3):
            wp.atomic_or(hit, world[i], 1)


@wp.kernel
def cover_faces(
    count: wp.array[int],
    pair: wp.array[wp.vec2i],
    world: wp.array[int],
    dist: wp.array[float],
    position: wp.array[wp.vec3],
    address: wp.array2d[int],
    force: wp.array2d[float],
    roles: wp.array[int],
    origin: wp.array2d[wp.vec3],
    rotation: wp.array2d[wp.mat33],
    sizes: wp.array2d[wp.vec3],
    box_geom: int,
    box_body: int,
    kind: int,
    crate_half: wp.vec3,
    crate_edges: wp.array[wp.vec4],
    resolution: wp.vec3i,
    face_words: int,
    occupied: wp.array2d[int],
    sides: wp.array[int],
    area: wp.array[float],
):
    i = wp.tid()
    if i >= count[0] or dist[i] > 0.0:
        return
    a, b = pair[i][0], pair[i][1]
    if a != box_geom and b != box_geom:
        return
    other = a
    if a == box_geom:
        other = b
    side = roles[other]
    w = world[i]
    row = address[i, 0]
    # 当前模型使用椭圆摩擦锥，第一行是法向约束力，单位 N。
    if side < 1 or side > 2 or row < 0 or force[w, row] <= 0.001:
        return
    p = wp.transpose(rotation[w, box_body]) * (position[i] - origin[w, box_body])
    h = crate_half if kind == 3 else sizes[w, box_geom]
    face = int(0)
    cell = int(0)
    patch_area = float(0.0)
    if kind == 3:
        # 倒角箱侧面按真实边段长和高度分格，上下面采用外接矩形格。
        face = 8 + int(p[2] >= 0.0)
        gap = wp.abs(wp.abs(p[2]) - h[2])
        along = float(0.0)
        length = float(0.0)
        for j in range(8):
            edge = crate_edges[j]
            d = wp.vec2(edge[2], edge[3])
            limit = wp.length(d)
            diff = wp.vec2(p[0] - edge[0], p[1] - edge[1])
            trial = wp.abs((diff[0] * d[1] - diff[1] * d[0]) / limit)
            if trial < gap:
                gap = trial
                face = j
                along = wp.dot(diff, d) / (limit * limit)
                length = limit
        if face < 8:
            nu = wp.max(1, int(wp.round(length / 0.016)))
            nv = resolution[2]
            u_frac = along
            v_frac = 0.5 + 0.5 * p[2] / h[2]
            patch_area = 20000.0 * length * h[2] / float(nu * nv)
        else:
            nu, nv = resolution[0], resolution[1]
            u_frac = 0.5 + 0.5 * p[0] / h[0]
            v_frac = 0.5 + 0.5 * p[1] / h[1]
            patch_area = 40000.0 * h[0] * h[1] / float(nu * nv)
        cell = wp.clamp(int(u_frac * float(nu)), 0, nu - 1) * nv + wp.clamp(
            int(v_frac * float(nv)), 0, nv - 1
        )
    elif kind != 0:
        r = h[0]
        nu, nv = resolution[0], resolution[1]
        theta = wp.atan2(p[1], p[0]) / 6.2831853 + 0.5
        band = float(0.0)
        if kind == 2:
            band = 0.5 + 0.5 * p[2] / r
            patch_area = 125663.706 * r * r / float(nu * nv)
        else:
            half = h[1]
            radius = wp.sqrt(p[0] * p[0] + p[1] * p[1])
            if wp.abs(wp.abs(p[2]) - half) < wp.abs(radius - r):
                face = 1 + int(p[2] >= 0.0)
                band = (radius / r) * (radius / r)
                patch_area = 31415.9265 * r * r / float(nu * nv)
            else:
                band = 0.5 + 0.5 * p[2] / half
                patch_area = 125663.706 * r * half / float(nu * nv)
        cell = wp.clamp(int(theta * float(nu)), 0, nu - 1) * nv + wp.clamp(
            int(band * float(nv)), 0, nv - 1
        )
    else:
        k = int(0)
        gap = wp.abs(wp.abs(p[0]) - h[0])
        for j in range(1, 3):
            trial = wp.abs(wp.abs(p[j]) - h[j])
            if trial < gap:
                k = j
                gap = trial
        u, v = (k + 1) % 3, (k + 2) % 3
        nu, nv = resolution[u], resolution[v]
        x = wp.clamp(int((0.5 + 0.5 * p[u] / h[u]) * float(nu)), 0, nu - 1)
        y = wp.clamp(int((0.5 + 0.5 * p[v] / h[v]) * float(nv)), 0, nv - 1)
        face = 2 * k + int(p[k] >= 0.0)
        cell = x * nv + y
        patch_area = 40000.0 * h[u] * h[v] / float(nu * nv)
    word = face * face_words + cell // 32
    mask = int(1) << (cell % 32)
    previous = wp.atomic_or(occupied, w, word, mask)
    wp.atomic_or(sides, w, side)
    if (previous & mask) == 0:
        wp.atomic_add(area, w, patch_area)


class GraspContacts:
    """每个 2 ms 子步捕获底盘接触，50 Hz 统计两臂当拍共同覆盖的箱面网格。"""

    def __init__(self, physics):
        self.p = physics
        self.roles = wp.array(geom_roles(physics.host), dtype=int)
        self.kind = ("box", "cylinder", "sphere", "beveled_crate").index(physics.kind)
        half = np.asarray(CRATE_SIZE) / 2
        self.crate_half = wp.vec3(*half)
        if self.kind == 3:
            vertices = hull()[0][:8, :2]
            edges = np.concatenate(
                (vertices, np.roll(vertices, -1, axis=0) - vertices), axis=1
            )
        else:
            edges = np.zeros((0, 4))
        self.crate_edges = wp.array(edges, dtype=wp.vec4)
        size = half if self.kind == 3 else physics.host.geom_size[physics.geom]
        bins = np.maximum(1, np.rint(2 * size / 0.016).astype(int))
        if self.kind in (1, 2):
            r, h = physics.host.geom_size[physics.geom, :2]
            nu = max(1, round(2 * np.pi * r / 0.016))
            nv = max(1, round((2 * r if self.kind == 2 else 2 * h) / 0.016))
            bins = np.array([nu, nv, 1])
        self.bins = wp.vec3i(*[int(i) for i in bins])
        self.face_words = (int(max(bins)) ** 2 + 31) // 32
        self.hit = wp.zeros(physics.n, dtype=int)
        self.sides = wp.zeros(physics.n, dtype=int)
        self.area = wp.zeros(physics.n, dtype=float)
        faces = 10 if self.kind == 3 else 6
        self.cells = wp.zeros((physics.n, faces * self.face_words), dtype=int)
        self.hit_t, self.sides_t, self.area_t = [
            wp.to_torch(t) for t in (self.hit, self.sides, self.area)
        ]

    def substep(self):
        """将本物理子步发生的任何箱–底盘交叠锁存到当前控制步。"""
        p = self.p
        c = p.d.contact
        wp.launch(
            check_chassis,
            len(c.dist),
            [p.d.nacon, c.geom, c.worldid, c.dist, self.roles, p.geom, self.hit],
        )

    def coverage(self, roles=None):
        """以 16 mm 标称网格估计实际受力触点覆盖，返回双侧同时夹持面积（cm²）。"""
        p = self.p
        c = p.d.contact
        self.cells.zero_()
        self.sides.zero_()
        self.area.zero_()
        wp.launch(
            cover_faces,
            len(c.dist),
            [
                p.d.nacon,
                c.geom,
                c.worldid,
                c.dist,
                c.pos,
                c.efc_address,
                p.d.efc.force,
                self.roles if roles is None else roles,
                p.d.xpos,
                p.d.xmat,
                p.m.geom_size,
                p.geom,
                p.box,
                self.kind,
                self.crate_half,
                self.crate_edges,
                self.bins,
                self.face_words,
                self.cells,
                self.sides,
                self.area,
            ],
        )
        return self.area_t * (self.sides_t == 3)
