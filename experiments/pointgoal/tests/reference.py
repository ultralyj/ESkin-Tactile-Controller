"""用 MuJoCo 4.0.1 原生 PID 生成跨后端的双臂、转向和抱箱参考轨迹。"""

import argparse
from pathlib import Path

import mujoco
import numpy as np

from tacdex.armor_metrics import contact_links
from tacdex.model import ARMS, build_model, wheels


def wrist_ik(m, data, side, target, initial):
    """对指定手腕位置做阻尼最小二乘逆解，角度单位为 rad。"""
    joints = [m.joint(f"{side}_joint{i}") for i in range(1, 7)]
    qp = [j.qposadr[0] for j in joints]
    qv = [j.dofadr[0] for j in joints]
    q = initial.copy()
    jac = np.zeros((3, m.nv))
    body = m.body(side + "_link6").id
    for _ in range(110):
        data.qpos[qp] = q
        mujoco.mj_kinematics(m, data)
        mujoco.mj_comPos(m, data)
        mujoco.mj_jacBody(m, data, jac, None, body)
        j = jac[:, qv]
        residual = np.array(target) - data.xpos[body]
        dq = j.T @ np.linalg.solve(j @ j.T + 0.0005 * np.eye(3), residual)
        q = np.clip(
            q + np.clip(dq, -0.1, 0.1),
            [j.range[0] for j in joints],
            [j.range[1] for j in joints],
        )
        if np.linalg.norm(residual) < 0.0005:
            break
    return q


def reference(dest):
    """写入独立的原生轨迹，含 50 Hz 指令及双侧与箱体接触的观测。"""
    m, _ = build_model(native_pid=True)
    qp = [m.joint(k).qposadr[0] for k in ARMS]
    ad = m.actuator_actadr[2:]
    ge = m.geom("carton").id
    data = mujoco.MjData(m)
    links = contact_links(m)
    initial = np.array(
        [-0.55, -1.68, -1.10, 0.0, 0.0, 0.0, 0.55, -1.68, -1.10, 0.0, 0.0, 0.0]
    )

    def arms(x, z):
        return np.concatenate(
            [
                wrist_ik(m, data, side, [sign * x, -0.50, z], initial[i : i + 6])
                for side, sign, i in (("l", 1, 0), ("r", -1, 6))
            ]
        )

    opened, clamp, raised = arms(0.33, 0.48), arms(0.173, 0.46), arms(0.173, 0.64)
    cases = {}
    for mode in ("drive", "swing", "clamp"):
        mujoco.mj_resetData(m, data)
        start = opened if mode == "clamp" else np.zeros(12)
        data.qpos[qp] = start
        data.act[ad] = start
        data.ctrl[2:] = start
        if mode == "clamp":
            data.qpos[-7:-4] = [0, -0.50, 0.30]
        init = data.qpos.copy()
        rows, cmds, active, contacts = [], [], [], []
        for t in range(180):
            v = w = 0.0
            cmd = start.copy()
            if mode == "drive":
                v = 0.15 if 15 <= t < 140 else 0.0
                w = 0.45 if 50 <= t < 125 else 0.0
            if mode == "swing" and t >= 12:
                cmd = np.tile([0.45, -0.35, 0.55, -0.12, 0.15, -0.25], 2) * (
                    1.0 if t < 85 else -0.6
                )
            if mode == "clamp":
                cmd = (
                    opened
                    + (clamp - opened) * np.clip((t - 15) / 50, 0, 1)
                    + (raised - clamp) * np.clip((t - 85) / 55, 0, 1)
                )
            left, right = wheels(v, w)
            data.ctrl[:2] = [right, left]
            data.ctrl[2:] = cmd
            mujoco.mj_step(m, data, nstep=10)
            mujoco.mj_kinematics(m, data)
            touched = set()
            for c in data.contact:
                if ge in (c.geom1, c.geom2):
                    other = c.geom1 if c.geom2 == ge else c.geom2
                    name = links[other]
                    if name[:2] in ("l_", "r_"):
                        touched.add(name[0])
            rows.append(data.qpos.copy())
            active.append(data.act[ad].copy())
            contacts.append([s in touched for s in ("l", "r")])
            cmds.append(np.r_[cmd, v, w])
        cases.update(
            {
                mode + "_initial": init,
                mode + "_q": rows,
                mode + "_commands": cmds,
                mode + "_setpoint": active,
                mode + "_contacts": contacts,
            }
        )
        print(
            mode,
            "bilateral",
            np.array(contacts).all(1).sum(),
            "max_z",
            np.array(rows)[:, -5].max(),
        )
    np.savez_compressed(dest, **cases, version=mujoco.__version__,
                        robot_model=m.names.split(b"\0", 1)[0].decode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    reference(parser.parse_args().dest)
