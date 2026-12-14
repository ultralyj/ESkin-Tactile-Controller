"""回放原生 4.0.1 的固定指令，比较单卡后端的物理量与两臂夹持。"""

import json
from pathlib import Path

import numpy as np
import torch
import warp as wp
import mujoco

from tacdex.armor_metrics import contact_links
from tacdex.physics import Physics


def verify():
    """对比逐子步限速、双臂角、底盘圆弧和双侧接触抬升。"""
    ref = np.load(Path(__file__).with_name("native_reference.npz"))
    modes = ["drive", "swing", "clamp"]
    p = Physics(3)
    assert ref["robot_model"].item() == p.host.names.split(b"\0", 1)[0].decode()
    assert np.max(p.host.geom_margin) == 0
    assert not p.host.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_MULTICCD)
    q = p.q.new_tensor(np.stack([ref[s + "_initial"] for s in modes]))
    p.q.copy_(q)
    p.targets.copy_(q[:, p.arm_q])
    p.ctrl[:, 2:] = p.targets
    cmds = q.new_tensor(np.stack([ref[s + "_commands"] for s in modes], 1))
    points, qs = [], []
    visits = []
    names = contact_links(p.host)
    left = q.new_tensor([n.startswith("l_") for n in names]).bool()
    right = q.new_tensor([n.startswith("r_") for n in names]).bool()
    for cmd in cmds:
        p.command(cmd[:, :12], cmd[:, 12], cmd[:, 13])
        p.advance()
        qs.append(p.q.clone())
        points.append(p.ctrl[:, 2:].clone())
        con = p.d.contact
        pairs = wp.to_torch(con.geom).long()
        valid = (
            torch.arange(len(pairs), device=q.device) < wp.to_torch(p.d.nacon)[0]
        ) & (wp.to_torch(con.worldid) == 2)
        other = torch.where(pairs[:, 0] == p.geom, pairs[:, 1], pairs[:, 0]).clamp(
            0, len(names) - 1
        )
        valid &= (pairs == p.geom).any(1)
        visits.append(
            torch.stack(((valid & left[other]).any(), (valid & right[other]).any()))
        )
    state = torch.stack(qs).cpu().numpy()
    control = torch.stack(points).cpu().numpy()
    both = torch.stack(visits).all(1).sum().item()
    report = {}
    for i, s in enumerate(modes):
        baseline = ref[s + "_q"]
        report[s] = dict(
            setpoint_max_rad=float(np.abs(control[:, i] - ref[s + "_setpoint"]).max()),
            arm_rmse_rad=float(
                np.sqrt(((baseline[:, p.arm_q] - state[:, i, p.arm_q]) ** 2).mean())
            ),
            base_xy_final_diff_m=float(
                np.linalg.norm(baseline[-1, :2] - state[-1, i, :2])
            ),
            box_peak_z_m=float(state[:, i, -5].max()),
            reference_box_peak_z_m=float(baseline[:, -5].max()),
        )
    def yaw(v):
        return np.arctan2(
            2 * (v[3] * v[6] + v[4] * v[5]), 1 - 2 * (v[5] ** 2 + v[6] ** 2)
        )
    report["drive"]["final_yaw_diff_rad"] = float(
        abs(yaw(state[-1, 0]) - yaw(ref["drive_q"][-1]))
    )
    report["clamp"]["bilateral_steps"] = both
    report["clamp"]["reference_bilateral_steps"] = int(
        ref["clamp_contacts"].all(1).sum()
    )
    print(json.dumps(report, indent=2), flush=True)
    assert max(v["setpoint_max_rad"] for v in report.values()) < 3e-5
    assert report["swing"]["arm_rmse_rad"] < 0.08
    assert (
        report["drive"]["base_xy_final_diff_m"] < 0.08
        and report["drive"]["final_yaw_diff_rad"] < 0.15
    )
    assert both >= 25 and state[:, 2, -5].max() > 0.40
    assert not p.history_t.any()


if __name__ == "__main__":
    verify()
