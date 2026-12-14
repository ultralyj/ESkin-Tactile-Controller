"""Warp equivalent of NativeSkin, integrated into the captured 2 ms physics step."""

import numpy as np
import torch
import warp as wp

from .skin_sensors import RANGE_M, SkinFrame, SkinLayout


@wp.kernel
def _capture(touch_addr: wp.array[int], sensordata: wp.array2d[float],
             ids: wp.array[int], xyz: wp.array2d[wp.vec3], axes: wp.array2d[wp.mat33],
             body_pos: wp.array2d[wp.vec3], body_rot: wp.array2d[wp.mat33], base: int,
             period: int, ticks: wp.array[int], accumulator: wp.array2d[float],
             positions: wp.array2d[wp.vec3], normals: wp.array2d[wp.vec3], force: wp.array2d[float]):
    w, j = wp.tid()
    accumulator[w, j] += sensordata[w, touch_addr[j]]
    if (ticks[w] + 1) % period == 0:
        site = ids[j]
        yaw = wp.atan2(body_rot[w, base][1, 0], body_rot[w, base][0, 0])
        c, s = wp.cos(yaw), wp.sin(yaw)
        x = xyz[w, site] - body_pos[w, base]
        a = axes[w, site]
        n = wp.vec3(a[0, 2], a[1, 2], a[2, 2])
        positions[w, j] = wp.vec3(c*x[0]+s*x[1], c*x[1]-s*x[0], x[2])
        normals[w, j] = wp.vec3(c*n[0]+s*n[1], c*n[1]-s*n[0], n[2])
        force[w, j] = accumulator[w, j] / float(period)
        accumulator[w, j] = 0.0


@wp.kernel
def _capture_prox(period: int, ticks: wp.array[int], source: wp.array2d[float], addr: wp.array[int],
                  limit: float, prox: wp.array2d[float], valid: wp.array2d[int]):
    w, j = wp.tid()
    if (ticks[w] + 1) % period == 0:
        value = source[w, addr[j]]
        if value >= 0.0 and value <= limit:
            prox[w, j] = value
            valid[w, j] = 1
        else:
            prox[w, j] = limit
            valid[w, j] = 0


@wp.kernel
def _advance(ticks: wp.array[int]):
    w = wp.tid()
    ticks[w] += 1


class WarpSkin:
    def __init__(self, physics):
        self.p = physics
        self.layout = SkinLayout(physics.host)
        self.names = self.layout.names
        self.ids = wp.array(self.layout.sites, dtype=int)
        self.addr = wp.array(self.layout.prox_addr.astype(np.int32), dtype=int)
        self.touch_addr = wp.array(self.layout.touch_addr, dtype=int)
        self.full_touch_addr = torch.as_tensor(self.layout.full_touch_addr, dtype=torch.long, device=physics.device)
        shape = (physics.n, len(self.names))
        self.accum = wp.zeros(shape, dtype=float)
        self.xyz = wp.zeros(shape, dtype=wp.vec3)
        self.norm = wp.zeros(shape, dtype=wp.vec3)
        self.force = wp.zeros(shape, dtype=float)
        self.prox = wp.full((physics.n, len(self.layout.prox_addr)), value=RANGE_M, dtype=float)
        self.good = wp.zeros(self.prox.shape, dtype=int)
        self.ticks = wp.zeros(physics.n, dtype=int)

    def substep(self):
        p = self.p
        d = p.d
        wp.launch(_capture, self.accum.shape,
                  [self.touch_addr, d.sensordata, self.ids, d.site_xpos, d.site_xmat, d.xpos, d.xmat, self.layout.base,
                   self.layout.period, self.ticks, self.accum, self.xyz, self.norm, self.force])
        if self.prox.shape[1]:
            wp.launch(_capture_prox, self.prox.shape,
                      [self.layout.period, self.ticks, d.sensordata, self.addr, RANGE_M, self.prox, self.good])
        wp.launch(_advance, p.n, [self.ticks])

    def reset(self, ids):
        for field in (self.accum, self.xyz, self.norm, self.force, self.ticks):
            wp.to_torch(field)[ids] = 0
        if self.prox.shape[1]:
            wp.to_torch(self.good)[ids] = 0
            wp.to_torch(self.prox)[ids] = RANGE_M

    def full_forces(self):
        """Instantaneous [world, taxel] normal force in N, in layout.full_names order."""
        return wp.to_torch(self.p.d.sensordata).index_select(1, self.full_touch_addr)

    def read(self):
        ticks = wp.to_torch(self.ticks)
        age = ticks.remainder(self.layout.period)
        dt = self.p.host.opt.timestep
        f = wp.to_torch(self.force)
        prox = wp.to_torch(self.prox) if self.prox.shape[1] else f[:, :0]
        good = wp.to_torch(self.good).bool() if self.prox.shape[1] else prox.bool()
        return SkinFrame(wp.to_torch(self.xyz), wp.to_torch(self.norm), f, f > 0,
                         prox, good,
                         (ticks-age)*dt, age*dt, ticks >= self.layout.period)
