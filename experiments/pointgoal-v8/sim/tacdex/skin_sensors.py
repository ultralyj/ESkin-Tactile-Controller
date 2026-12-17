"""Named robot_skin_box touch sensors and TacDex arm observations (SI units)."""

from dataclasses import dataclass, replace
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


PERIOD_S = 0.05
RANGE_M = 0.08


def _arm_channels():
    """Pair the legacy row-major policy channels with the 4-by-4 physical boards."""
    for side, short in (("left", "l"), ("right", "r")):
        for native_link, policy_link in (("upper", "upper"), ("lower", "forearm")):
            for face, policy_face in (("inside", "inner"), ("outside", "outer")):
                if native_link == "upper":
                    rows = (4,) if face == "inside" else (5, 5)
                else:
                    rows = (3,) if face == "inside" else (4,)
                board = 0
                for chain, count in enumerate(rows, 1):
                    for sequence in range(count):
                        board += 1
                        for cell in range(1, 17):
                            row, col = divmod(cell - 1, 4)
                            policy = f"tactile_{short}_{policy_link}_{policy_face}_{board:02}_r{row+1}c{col+1}"
                            native = f"{side}_{native_link}_{face}_{chain}_s{sequence}_c{cell:02}"
                            yield policy, native


def attach_sensors(robot):
    """Add massless head camera and two outward IR beams on each forearm board."""
    head = robot.find(".//body[@name='head_camera_link']")
    # Same parent, orientation and vertical FOV as box_lift_multigoal/scene.xml.
    ET.SubElement(head, "camera", name="head_rgbd", fovy="75",
                  xyaxes="0.9999999999730151 -2.6984871461852955e-11 7.346410206594026e-06 "
                         "-3.893004291459876e-06 -0.8480500426528504 0.5299161491607353")
    sensors = robot.find("sensor")
    bodies = {body.get("name"): body for body in robot.iter("body")}
    for policy, native in _arm_channels():
        if "_forearm_" in policy and policy.endswith(("_r2c2", "_r3c3")):
            body = bodies[native]
            # The source places the taxel site at its body's origin, local +Z outward.
            beam = "ir_" + policy
            ET.SubElement(body, "site", name=beam, pos="0 0 .007", size=".001", rgba="0 0 0 0")
            ET.SubElement(sensors, "rangefinder", name="prox_" + policy, site=beam)


@dataclass
class SkinFrame:
    """Values at capture time, in the base-yaw frame. Age is relative to read()."""
    xyz_base: np.ndarray
    normal_base: np.ndarray
    force_N: np.ndarray
    valid: np.ndarray
    prox_m: np.ndarray
    prox_valid: np.ndarray
    stamp_s: float
    age_s: float
    ready: bool


class SkinLayout:
    def __init__(self, model):
        channels = list(_arm_channels())
        self.names, self.arm_touch_names = zip(*channels)
        self.sites = np.array([model.site(name).id for name in self.arm_touch_names], dtype=np.int32)
        self.touch_addr = np.array([model.sensor(name).adr[0] for name in self.arm_touch_names], dtype=np.int32)
        touch_ids = np.flatnonzero(model.sensor_type == mujoco.mjtSensor.mjSENS_TOUCH)
        self.full_names = tuple(model.sensor(int(i)).name for i in touch_ids)
        self.full_touch_addr = model.sensor_adr[touch_ids].astype(np.int32)
        if len(self.full_names) != 1072 or not set(self.arm_touch_names).issubset(self.full_names):
            raise ValueError("Expected the 1,072 robot_skin_box touch channels, including 672 arm taxels")
        self.prox_names = tuple(model.sensor(i).name for i in range(model.nsensor)
                                if (model.sensor(i).name or "").startswith("prox_tactile_"))
        if len(self.prox_names) not in (0, 28):
            raise ValueError("Incomplete set of forearm proximity channels")
        self.prox_addr = np.array([model.sensor(n).adr[0] for n in self.prox_names], dtype=np.int32)
        self.base = model.body("base_link").id
        self.period = round(PERIOD_S / model.opt.timestep)
        if not np.isclose(self.period * model.opt.timestep, PERIOD_S):
            raise ValueError("Physics timestep must divide the skin sampling period")


class NativeSkin:
    """Publish mean normal loads every 25 physical steps, retaining that sample at 50 Hz."""
    def __init__(self, model):
        self.model = model
        self.layout = SkinLayout(model)
        self.names = self.layout.names
        self.count = 0
        self.accumulated = np.zeros(len(self.names))
        self.frame = None

    def reset(self, data):
        self.count = 0
        self.accumulated.fill(0)
        self.frame = self._capture(data, ready=False)

    def _capture(self, data, ready):
        l = self.layout
        rot = data.xmat[l.base].reshape(3, 3)
        yaw = np.arctan2(rot[1, 0], rot[0, 0])
        c, s = np.cos(yaw), np.sin(yaw)
        basis = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        positions = (data.site_xpos[l.sites] - data.xpos[l.base]) @ basis
        normals = data.site_xmat[l.sites].reshape(-1, 3, 3)[:, :, 2] @ basis
        loads = self.accumulated / l.period
        prox = data.sensordata[l.prox_addr]
        good = ready & (prox >= 0) & (prox <= RANGE_M)
        return SkinFrame(positions, normals, loads, loads > 0, np.where(good, prox, RANGE_M),
                         good, float(data.time), 0., ready)

    def full_forces(self, data):
        """Instantaneous normal force in N, in layout.full_names order (including torso)."""
        return data.sensordata[self.layout.full_touch_addr]

    def substep(self, data):
        self.accumulated += data.sensordata[self.layout.touch_addr]
        self.count += 1
        if self.count == self.layout.period:
            self.frame = self._capture(data, ready=True)
            self.accumulated.fill(0)
            self.count = 0

    def read(self, data):
        if self.frame is None:
            raise RuntimeError("Reset the skin after resetting or initializing physics")
        return replace(self.frame, age_s=float(data.time) - self.frame.stamp_s)
