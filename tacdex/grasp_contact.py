"""从真实碰撞记录监督箱体避碰和抓取覆盖，不进入策略观测。"""

import numpy as np
import warp as wp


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
    h = sizes[w, box_geom]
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
    word = face * face_words + cell // 32
    mask = int(1) << (cell % 32)
    previous = wp.atomic_or(occupied, w, word, mask)
    wp.atomic_or(sides, w, side)
    if (previous & mask) == 0:
        wp.atomic_add(area, w, 40000.0 * h[u] * h[v] / float(nu * nv))


class GraspContacts:
    """每个 2 ms 子步捕获底盘接触，50 Hz 统计两臂当拍共同覆盖的箱面网格。"""

    def __init__(self, physics):
        self.p = physics
        self.roles = wp.array(geom_roles(physics.host), dtype=int)
        bins = np.maximum(
            1, np.rint(2 * physics.host.geom_size[physics.geom] / 0.016).astype(int)
        )
        self.bins = wp.vec3i(*[int(i) for i in bins])
        self.face_words = (int(max(bins)) ** 2 + 31) // 32
        self.hit = wp.zeros(physics.n, dtype=int)
        self.sides = wp.zeros(physics.n, dtype=int)
        self.area = wp.zeros(physics.n, dtype=float)
        self.cells = wp.zeros((physics.n, 6 * self.face_words), dtype=int)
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
                self.bins,
                self.face_words,
                self.cells,
                self.sides,
                self.area,
            ],
        )
        return self.area_t * (self.sides_t == 3)
