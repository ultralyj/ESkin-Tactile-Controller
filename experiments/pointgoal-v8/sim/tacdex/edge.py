"""v2.2.5 · Online box-side contact measurements, accumulated before refresh."""

import torch
import warp as wp


@wp.kernel
def accumulate_edge(
    count: wp.array[int],
    pair: wp.array[wp.vec2i],
    world: wp.array[int],
    position: wp.array[wp.vec3],
    address: wp.array2d[int],
    force: wp.array2d[float],
    groups: wp.array[int],
    origin: wp.array2d[wp.vec3],
    rotation: wp.array2d[wp.mat33],
    sizes: wp.array2d[wp.vec3],
    carton: int,
    body: int,
    dt: float,
    sums: wp.array3d[float],
):
    i = wp.tid()
    if i >= count[0]:
        return
    a, b = pair[i][0], pair[i][1]
    if a != carton and b != carton:
        return
    other = a
    if a == carton:
        other = b
    group = groups[other]
    w, row = world[i], address[i, 0]
    # Same arm groups and force cutoff as ArmorLoads.
    if group >= 4 or row < 0 or force[w, row] <= 0.001:
        return
    p = wp.transpose(rotation[w, body]) * (position[i] - origin[w, body])
    h = sizes[w, carton]
    # Same nearest-face assignment and tie order as cover_faces.
    axis = int(0)
    gap = wp.abs(wp.abs(p[0]) - h[0])
    if wp.abs(wp.abs(p[1]) - h[1]) < gap:
        gap = wp.abs(wp.abs(p[1]) - h[1])
        axis = 1
    if wp.abs(wp.abs(p[2]) - h[2]) < gap:
        return
    face = 2 * axis + int(p[axis] >= 0.0)
    impulse = dt * force[w, row]
    wp.atomic_add(sums, w, group, face, impulse)
    wp.atomic_add(sums, w, group, 4 + face, impulse * (h[2] - p[2]))


class EdgeLoads:
    """Each group keeps four impulses (N·s) and four first moments (N·s·m)."""

    def __init__(self, physics):
        self.p = physics
        self.sums = wp.zeros((physics.n, 4, 8), dtype=float)
        self.tensor = wp.to_torch(self.sums)

    def substep(self):
        p = self.p
        c = p.d.contact
        wp.launch(
            accumulate_edge, len(c.geom),
            [p.d.nacon, c.geom, c.worldid, c.pos, c.efc_address, p.d.efc.force,
             p.armor.groups, p.d.xpos, p.d.xmat, p.m.geom_size, p.geom, p.box,
             float(p.host.opt.timestep), self.sums],
        )


@torch.no_grad()
def observe(p, age, prev_edge, prev_face):
    """Sample once per 20 ms control interval, after any partial auto-reset.

    Edge columns are pairs (left, right) of distance in m, approach rate in
    m/s, valid distance and valid rate. Face 0 is invalid, 1..4 are -x,+x,-y,+y.
    Loads follow the first four armor groups on each arm's selected face.
    """
    sums = p.edge.tensor
    arms = sums[:, :2] + sums[:, 2:4]
    impulse, idx = arms[:, :, :4].max(dim=2)
    valid = (impulse > 0) & (age[:, None] > 0)
    face = torch.where(valid, idx + 1, 0)
    moment = arms[:, :, 4:].gather(2, idx.unsqueeze(2)).squeeze(2)
    distance = torch.where(valid, moment / impulse.clamp_min(1e-12), 0.)
    continuous = valid & (age[:, None] > 1) & (prev_edge[:, 4:6] > 0) & (face == prev_face)
    speed = torch.where(continuous, (prev_edge[:, :2] - distance) / .02, 0.)
    edge = torch.cat((distance, speed, valid.float(), continuous.float()), dim=1)
    loads = sums.gather(2, idx.repeat(1, 2).unsqueeze(2)).squeeze(2)
    return edge, face, torch.where(valid.repeat(1, 2), loads, 0.)
