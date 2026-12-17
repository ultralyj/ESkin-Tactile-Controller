"""V4.6.0 Split forearm impulses without altering the original 9-group result."""
import numpy as np
import warp as wp

from tacdex import armor


class SplitLoads(armor.ArmorLoads):
    """One backing buffer so Physics.advance clears both views before graph replay."""

    def __init__(self, physics):
        super().__init__(physics)
        group = armor.surface_groups(physics.host)
        pad = np.array([physics.host.geom(i).name.startswith("pad_")
                        for i in range(len(group))])
        # 0/1 forearm pads, 2/3 forearm non-pad, 4 all other geometry.
        split_id = np.where(group < 2, group + 2 * (~pad), 4).astype(np.int32)
        if not np.all(np.bincount(split_id, minlength=5)[:2] == 112):
            raise ValueError("Expected 112 tactile pads on each forearm")
        self.split_id = wp.array(split_id, dtype=int)
        n = len(armor.GROUPS)
        self.impulses = wp.zeros((physics.n, n+5, 2), dtype=float)
        tensor = wp.to_torch(self.impulses)
        self.tensor = tensor[:, :n]
        self.split = tensor[:, n:n+4].view(physics.n, 2, 2, 2)
        self.split_buffer = self.impulses[:, n:, :]

    def substep(self):
        super().substep()
        p = self.p
        c = p.d.contact
        wp.launch(armor.accumulate_loads, len(c.geom), [
            p.d.nacon, c.geom, c.worldid, c.frame, c.dim,
            c.efc_address, p.d.efc.force, self.split_id,
            p.geom, float(p.host.opt.timestep), self.split_buffer,
        ])


def install():
    """Call before initialize(), since the physics step captures the contact kernels."""
    armor.ArmorLoads = SplitLoads
