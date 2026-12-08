"""Verify simulation behavior and optionally compare wrist frames to the source URDF."""

import argparse
import math
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from demo import ARMS, FINAL_POSE, LEFT, RIGHT, command, drive, load_scene, set_arms


def check(ok, label):
    if not ok:
        raise RuntimeError(label)


def settled(model, seconds):
    data = mujoco.MjData(model)
    advance(model, data, seconds)
    return data


def advance(model, data, seconds):
    steps = round(seconds / model.opt.timestep)
    start = data.time
    mujoco.mj_step(model, data, nstep=steps)
    mujoco.mj_forward(model, data)
    check(abs(data.time - start - steps * model.opt.timestep) < 1e-7, "Unexpected time reset")
    check(not data.warning.number.any() and np.isfinite(data.qpos).all(), "Simulation warning")
    check(data.body("base_link").xmat.reshape(3, 3)[2, 2] > 0.98, "Base tilt")


def yaw(data):
    rotation = data.body("base_link").xmat.reshape(3, 3)
    return math.atan2(rotation[1, 0], rotation[0, 0])


def verify_motion(model):
    data = settled(model, 10)
    normal = {name: 0.0 for name in ("tire_link_left_wheel", "tire_link_right_wheel")}
    for index, contact in enumerate(data.contact):
        names = [model.geom(int(i)).name for i in contact.geom]
        for name in normal:
            if "floor" in names and name in names:
                force = np.zeros(6)
                mujoco.mj_contactForce(model, data, index, force)
                normal[name] += force[0]
    check(min(normal.values()) > 10 and np.linalg.norm(data.qvel[:6]) < 0.01, "Static support")
    print("Static drive loads [N]:", {k: round(float(v), 1) for k, v in normal.items()})

    for sign in (1, -1):
        data = settled(model, 1)
        start = data.qpos[:2].copy()
        drive(model, data, sign * 0.15, 0)
        advance(model, data, 2)
        dx, dy = data.qpos[:2] - start
        check(-sign * dy > 0.22 and abs(dx) < 0.04 and abs(yaw(data)) < 0.15, "Straight drive")
        print(f"Drive {sign:+d}: dx={dx:.3f}, dy={dy:.3f} m")

        data = settled(model, 1)
        start = data.qpos[:2].copy()
        drive(model, data, 0, sign * 0.4)
        advance(model, data, 3)
        angle = yaw(data)
        drift = np.linalg.norm(data.qpos[:2] - start)
        check(sign * angle > 0.8 and drift < 0.07, "In-place turn")
        drive(model, data, 0, 0)
        advance(model, data, 1)
        check(np.linalg.norm(data.qvel[:6]) < 0.02, "Stop")
        print(f"Turn {sign:+d}: yaw={math.degrees(angle):.1f} deg, drift={drift:.3f} m")

    for name, velocity, yaw_sign in ((LEFT, -1.0, -1), (RIGHT, 1.0, 1)):
        data = settled(model, 1)
        data.actuator(name).ctrl = velocity
        advance(model, data, 2)
        check(yaw_sign * yaw(data) > 0.1 and data.qpos[1] < -0.025, f"Single wheel {name}")

    worst = 0
    for name in ARMS:
        data = settled(model, 1)
        before = np.array([data.joint(n).qpos[0] for n in ARMS])
        set_arms(model, data, {name: 0.15})
        advance(model, data, 1.5)
        delta = np.array([data.joint(n).qpos[0] for n in ARMS]) - before
        delta[ARMS.index(name)] -= 0.15
        worst = max(worst, np.max(np.abs(delta)))
    check(worst < 0.04, "Individual joint response")
    print(f"12 individual arm motions: maximum incremental error {np.rad2deg(worst):.3f} deg")

    data = mujoco.MjData(model)
    hold_error = 0.0
    for _ in range(round(13 / model.opt.timestep)):
        command(model, data)
        mujoco.mj_step(model, data)
        if 1 < data.time < 7.5:
            hold_error = max(hold_error, *(abs(data.joint(n).qpos[0]) for n in ARMS))
    error = max(abs(data.joint(n).qpos[0] - q) for n, q in FINAL_POSE.items())
    check(hold_error < 0.06 and error < 0.06 and not data.warning.number.any(), "Combined motion")
    check(abs(data.time - 13) < 1e-6 and data.qpos[1] < -0.45 and yaw(data) > 0.65, "Demo trajectory")
    print(f"Combined motion: hold={np.rad2deg(hold_error):.2f}, final={np.rad2deg(error):.2f} deg")


def rotation(axis, angle):
    x, y, z = axis / np.linalg.norm(axis)
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(angle) * skew + (1 - math.cos(angle)) * (skew @ skew)


def verify_fk(model, path):
    joints = {j.find("child").get("link"): j for j in ET.parse(path).findall("joint")}
    data = mujoco.MjData(model)
    worst_pos = worst_angle = 0.0
    for scale in (0, 1, -0.6):
        angles = {n: q * scale for n, q in FINAL_POSE.items()}
        for n, q in angles.items():
            data.joint(n).qpos = q
        mujoco.mj_forward(model, data)
        for tip in ("l_link6", "r_link6"):
            chain = []
            link = tip
            while link != "base_link":
                j = joints[link]
                chain.append(j)
                link = j.find("parent").get("link")
            transform = np.eye(4)
            for j in reversed(chain):
                origin = j.find("origin")
                local = np.eye(4)
                local[:3, 3] = np.fromstring(origin.get("xyz"), sep=" ")
                roll, pitch, heading = np.fromstring(origin.get("rpy"), sep=" ")
                x, y, z = np.eye(3)
                rot = rotation(z, heading) @ rotation(y, pitch) @ rotation(x, roll)
                if j.get("name") in angles:
                    rot = rot @ rotation(np.fromstring(j.find("axis").get("xyz"), sep=" "), angles[j.get("name")])
                local[:3, :3] = rot
                transform = transform @ local
            base, wrist = data.body("base_link"), data.body(tip)
            inverse = base.xmat.reshape(3, 3).T
            pos = inverse @ (wrist.xpos - base.xpos)
            rot = inverse @ wrist.xmat.reshape(3, 3)
            worst_pos = max(worst_pos, np.linalg.norm(transform[:3, 3] - pos))
            cosine = (np.trace(rot.T @ transform[:3, :3]) - 1) / 2
            worst_angle = max(worst_angle, math.degrees(math.acos(np.clip(cosine, -1, 1))))
    check(worst_pos < 0.001 and worst_angle < 0.1, "URDF wrist FK")
    print(f"URDF wrist FK: {worst_pos * 1000:.8f} mm, {worst_angle:.8f} deg")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", help="source URDF for independent wrist FK comparison")
    args = parser.parse_args()
    model = load_scene()
    if args.urdf:
        verify_fk(model, args.urdf)
    verify_motion(model)
