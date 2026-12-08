"""Measure the box against the chassis shell and its physical contact geoms."""
import mujoco as mj
import numpy as np


class MotionAudit:
    def __init__(self, env):
        m, d = env.m, env.d
        geom = next(i for i in range(m.ngeom) if m.geom_bodyid[i] == env.base
                    and m.geom_type[i] == mj.mjtGeom.mjGEOM_MESH)
        mesh = m.geom_dataid[geom]
        start = m.mesh_vertadr[mesh]
        vertices = m.mesh_vert[start:start + m.mesh_vertnum[mesh]]
        world = vertices @ d.geom_xmat[geom].reshape(3, 3).T + d.geom_xpos[geom]
        self.front = float(-np.min((world - d.xpos[env.base]) @ d.xmat[env.base].reshape(3, 3)[:, 1]))
        self.chassis = np.array([m.geom_bodyid[i] == env.base or "wheel" in m.body(m.geom_bodyid[i]).name
                                 for i in range(m.ngeom)])
        box_rotation = d.xmat[env.box].reshape(3, 3)
        self.initial_yaw = np.arctan2(box_rotation[1, 0], box_rotation[0, 0])
        self.stages = {}

    def measure(self, env, stage):
        d = env.d
        back = d.xmat[env.base].reshape(3, 3)[:, 1]
        rot = d.xmat[env.box].reshape(3, 3)
        gap = float((d.xpos[env.base] - d.xpos[env.box]) @ back
                    - np.abs(back @ rot) @ env.m.geom_size[env.boxgeom] - self.front)
        pairs = d.contact.geom
        hit = bool(np.any(((pairs[:, 0] == env.boxgeom) & self.chassis[pairs[:, 1]])
                          | ((pairs[:, 1] == env.boxgeom) & self.chassis[pairs[:, 0]])))
        tilt = float(np.rad2deg(np.arccos(np.clip(rot[2, 2], -1, 1))))
        yaw = np.arctan2(rot[1, 0], rot[0, 0]) - self.initial_yaw
        self.yaw_deg = float(np.rad2deg(np.arctan2(np.sin(yaw), np.cos(yaw))))
        stats = self.stages.setdefault(stage, dict(steps=0, contact_steps=0, min_gap_m=gap,
                                                    peak_tilt_deg=0., peak_yaw_deg=0.,
                                                    tilt_sq_sum=0., gap_cost_sum=0.))
        stats["steps"] += 1
        stats["contact_steps"] += hit
        stats["min_gap_m"] = min(gap, stats["min_gap_m"])
        stats["peak_tilt_deg"] = max(tilt, stats["peak_tilt_deg"])
        stats["peak_yaw_deg"] = max(abs(self.yaw_deg), stats["peak_yaw_deg"])
        stats["tilt_sq_sum"] += tilt * tilt
        stats["gap_cost_sum"] += max(0., (.020 - gap) / .010) ** 2
        self.gap, self.hit = gap, hit
        return gap, hit
