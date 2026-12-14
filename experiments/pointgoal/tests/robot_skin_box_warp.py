"""Press the screenshot model's pads with the training carton's GPU collision geometry."""

import mujoco
import numpy as np
import torch
import warp as wp

from tacdex.model import DIMENSIONS
from tacdex.physics import Physics
from tacdex.skin_sensors import SkinLayout


TARGETS = (
    "front_r2_s2_c06", "back_r3_s2_c06",
    "left_upper_inside_1_s0_c06", "right_upper_inside_1_s0_c06",
    "left_lower_outside_1_s1_c06", "right_lower_outside_1_s1_c06",
)
PROBE_WIDTH_M = 0.008
INDENT_M = 0.001


def pad_pose(model, data, name):
    site = model.site(name).id
    rotation = data.site_xmat[site].reshape(3, 3)
    radius = model.geom("pad_" + name).size[0]
    center = data.site_xpos[site] + rotation[:, 2] * (radius + PROBE_WIDTH_M / 2 - INDENT_M)
    quat = np.empty(4)
    mujoco.mju_mat2Quat(quat, rotation.ravel())
    return np.r_[center, quat]


def set_pose_and_step(physics, pose):
    # Prescribe the indenter pose for each step while solving the real contact constraints.
    physics.q.copy_(physics.q0.expand_as(physics.q))
    physics.q[0, -7:] = pose
    physics.v.zero_()
    physics.advance(substeps=1)


def pair_normal_force(physics, other):
    count = int(wp.to_torch(physics.d.nacon)[0])
    contacts = physics.d.contact
    pairs = wp.to_torch(contacts.geom)[:count]
    selected = (pairs == physics.geom).any(1) & (pairs == other).any(1)
    rows = wp.to_torch(contacts.efc_address)[:count, 0][selected].long()
    return wp.to_torch(physics.d.efc.force)[0, rows[rows >= 0]].sum().item()


def verify(sensors):
    physics = Physics(1, sensors=sensors)
    layout = SkinLayout(physics.host)
    reference = mujoco.MjData(physics.host)
    mujoco.mj_forward(physics.host, reference)
    full = wp.to_torch(physics.d.sensordata)
    addr = torch.as_tensor(layout.full_touch_addr, device=physics.device).long()
    assert physics.touch_names == layout.full_names
    distant = physics.q.new_tensor([3, 3, 3, 1, 0, 0, 0])
    size = physics.q.new_full((1, 3), PROBE_WIDTH_M)
    # Isolate one pad using an 8 mm cube. Keep the carton's nominal 1 kg solver mass.
    scale = float(np.prod(DIMENSIONS["box"])) / PROBE_WIDTH_M**3
    physics.resize(torch.arange(1, device=physics.device), size, mass_scale=scale)
    steps = layout.period if sensors else 1
    for name in TARGETS:
        pose = physics.q.new_tensor(pad_pose(physics.host, reference, name))
        force_addr = int(physics.host.sensor(name).adr[0])
        loads = []
        for _ in range(steps):
            set_pose_and_step(physics, pose)
            loads.append(full[0, force_addr].clone())
        measured = torch.stack(loads)
        contact = pair_normal_force(physics, physics.host.geom("pad_" + name).id)
        assert contact > 0, f"No positive carton/pad contact for {name}"
        torch.testing.assert_close(physics.touch_forces, full[:, addr])
        np.testing.assert_allclose(measured[-1].item(), contact, rtol=2e-4, atol=1e-7)
        if sensors:
            torch.testing.assert_close(physics.skin.full_forces(), full[:, addr])
            frame = physics.skin.read()
            assert frame.ready.item() and frame.force_N.shape == (1, 672)
            assert frame.prox_m.shape == (1, 28)
            if name in layout.arm_touch_names:
                index = layout.arm_touch_names.index(name)
                torch.testing.assert_close(frame.force_N[0, index], measured.mean())
        for _ in range(steps):
            set_pose_and_step(physics, distant)
        assert not full[:, addr].any(), f"Touch persisted on release of {name}"
        if sensors:
            assert not physics.skin.read().force_N.any()
        assert not physics.history_t.any(), "Warp contact or constraint buffer overflow"
        print(f"sensors={sensors} {name}: {contact:.6f} N, release 0 N", flush=True)


if __name__ == "__main__":
    verify(sensors=False)
    verify(sensors=True)
