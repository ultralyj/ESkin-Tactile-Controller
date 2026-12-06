"""校验底盘事件锁存，及受力、双侧、去重的实时面积估计。"""

import torch
import warp as wp

from tacdex.physics import Physics


def verify():
    p = Physics(2, monitor_contacts=True)
    g = p.grasp
    c = p.d.contact
    pairs = wp.to_torch(c.geom)
    world = wp.to_torch(c.worldid)
    dist = wp.to_torch(c.dist)
    pos = wp.to_torch(c.pos)
    addr = wp.to_torch(c.efc_address)
    count = wp.to_torch(p.d.nacon)
    force = wp.to_torch(p.d.efc.force)
    roles = wp.to_torch(g.roles)
    left, right, chassis = [int((roles == i).nonzero()[0]) for i in (1, 2, 3)]
    floor = p.host.geom("floor").id
    ids = slice(0, 6)
    count[0] = 6
    world[ids] = 0
    world[5] = 1
    pairs[ids] = pairs.new_tensor(
        [
            [p.geom, left],
            [left, p.geom],
            [right, p.geom],
            [p.geom, left],
            [floor, p.geom],
            [chassis, p.geom],
        ]
    )
    dist[ids] = -0.0001
    addr[ids, 0] = torch.arange(6, device=p.device)
    force[:, :6] = 0.5
    p.rot[:, p.box] = torch.eye(3, device=p.device)
    p.pos[:, p.box] = 0
    pos[ids] = pos.new_tensor(
        [
            [0.225, 0.02, 0],
            [0.225, 0.02, 0],
            [-0.225, 0.02, 0],
            [0.225, 0.08, 0],
            [0, 0, -0.3],
            [0, 0, 0.3],
        ]
    )
    area = float(g.coverage()[0])
    expected = 10000 * 0.35 * 0.60 / (22 * 38)
    assert abs(area - 3 * expected) < 1e-4
    force[0, 3] = 0
    assert abs(float(g.coverage()[0]) - 2 * expected) < 1e-4
    dist[2] = 0.001
    assert float(g.coverage()[0]) == 0
    g.hit.zero_()
    g.substep()
    dist[5] = 1
    g.substep()
    assert g.hit_t.tolist() == [0, 1]
    g.hit.zero_()
    g.substep()
    assert g.hit_t.tolist() == [0, 0]
    print("底盘事件、世界隔离、受力双侧和面格去重通过")


if __name__ == "__main__":
    verify()
