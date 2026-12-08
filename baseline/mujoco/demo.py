"""Mobile dual-arm demonstration. Joint angles are in radians."""

import argparse
import math
import time
from pathlib import Path

import mujoco
import numpy as np


SCENE = Path(__file__).with_name("scene.xml")
RADIUS = 0.0845
TRACK = 0.296
LEFT = "jiont_left_wheel"  # Source URDF spelling
RIGHT = "joint_right_wheel"
ARMS = tuple(f"{side}_joint{i}" for side in ("l", "r") for i in range(1, 7))
FINAL_POSE = dict(zip(ARMS, (0.35, -0.32, 0.46, 0.23, -0.25, 0.44,
                             -0.22, -0.25, 0.37, -0.32, 0.27, -0.38)))
DURATION = 13.0


def load_scene():
    # Windows MuJoCo can open a local filename inside a non-ASCII directory.
    path = SCENE.name if Path.cwd() == SCENE.parent else str(SCENE)
    return mujoco.MjModel.from_xml_path(path)


def drive(model, data, forward, yaw_rate):
    """Set body-forward (-Y) velocity in m/s and CCW yaw rate in rad/s."""
    left = -(forward - yaw_rate * TRACK / 2) / RADIUS
    right = (forward + yaw_rate * TRACK / 2) / RADIUS
    # Scale both commands together so wheel limits preserve turn curvature.
    limit = model.actuator(RIGHT).ctrlrange[1]
    scale = max(1.0, abs(left) / limit, abs(right) / limit)
    data.actuator(LEFT).ctrl = left / scale
    data.actuator(RIGHT).ctrl = right / scale


def set_arms(model, data, targets):
    """Apply a partial mapping of named arm joints to position targets."""
    for name, target in targets.items():
        if name not in ARMS:
            raise ValueError(f"Unknown arm joint: {name}")
        low, high = model.actuator(name).ctrlrange
        if not low <= target <= high:
            raise ValueError(f"{name} target {target} outside [{low}, {high}]")
    for name, target in targets.items():
        data.actuator(name).ctrl = target


def ramp(t):
    x = min(1.0, max(0.0, t))
    return x * x * (3.0 - 2.0 * x)


def command(model, data):
    t = data.time
    forward = 0.18 * (ramp((t - 1) / 0.6) - ramp((t - 4) / 0.6))
    yaw_rate = 0.45 * (ramp((t - 5) / 0.6) - ramp((t - 7) / 0.6))
    drive(model, data, forward, yaw_rate)
    # Hold the initial pose for the drive, then move each arm independently.
    fraction = ramp((t - 8) / 2.5)
    set_arms(model, data, {name: angle * fraction for name, angle in FINAL_POSE.items()})


def simulate(model, data, viewer=None):
    start = time.monotonic()
    while data.time < DURATION and (viewer is None or viewer.is_running()):
        command(model, data)
        mujoco.mj_step(model, data)
        if viewer is not None:
            viewer.sync()
            time.sleep(max(0.0, start + data.time - time.monotonic()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true", help="run without opening a window")
    args = parser.parse_args()
    model = load_scene()
    data = mujoco.MjData(model)
    if args.headless:
        simulate(model, data)
    else:
        import mujoco.viewer as viewer
        with viewer.launch_passive(model, data) as window:
            window.cam.lookat[:] = (0, -0.25, 1.03)
            window.cam.distance = 3.4
            window.cam.azimuth = -55
            window.cam.elevation = -14
            simulate(model, data, window)
    mujoco.mj_forward(model, data)
    rotation = data.body("base_link").xmat.reshape(3, 3)
    heading = math.degrees(math.atan2(rotation[1, 0], rotation[0, 0]))
    errors = [abs(data.joint(n).qpos[0] - data.actuator(n).ctrl[0]) for n in ARMS]
    print(f"t={data.time:.2f}s  base_xy={data.qpos[:2].round(3)} m  "
          f"yaw={heading:.1f} deg  max_arm_error={np.rad2deg(max(errors)):.2f} deg")


if __name__ == "__main__":
    main()
