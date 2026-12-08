"""Goal-conditioned lift teacher. Dimensions and lengths are in metres."""
import json
from itertools import count
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import mujoco as mj
import numpy as np

from task import DT, ROOT, LiftTask, ramp


def box_model(size, chassis_contact=False):
    size = np.asarray(size, dtype=float)
    if size.shape != (3,) or not np.isfinite(size).all() or np.any(size <= 0):
        raise ValueError("Box dimensions must be three positive lengths in metres")
    xml = ET.parse(ROOT / "scene.xml").getroot()
    xml.find("compiler").set("meshdir", str(ROOT / "meshes"))
    if chassis_contact:
        shell = xml.find(".//body[@name='base_link']/geom[@mesh='base_link']")
        shell.set("name", "chassis_shell")
        contact = xml.find("contact")
        if contact is None:
            contact = ET.SubElement(xml, "contact")
        ET.SubElement(contact, "pair", geom1="chassis_shell", geom2="box_surface")
    box = xml.find(".//body[@name='floor_box']")
    box.set("pos", f"0 -2 {size[2] / 2}")
    box.find("geom").set("size", " ".join(map(str, size / 2)))
    inertia = box.find("inertial")
    squared = size**2
    inertia.set("diaginertia", " ".join(map(str, float(inertia.get("mass")) *
                                            (squared.sum() - squared) / 12)))
    return mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))


@dataclass(frozen=True)
class Policy:
    closure_m: float
    forward_per_m: float
    extra_closure_per_m: float
    height_gain: float

    @classmethod
    def load(cls):
        return cls(**json.loads((ROOT / "policy.json").read_text())["parameters"])


TOLERANCE = .01
HOLD_STEPS = round(1.0 / DT)


class Score:
    """Same 25 Hz box/skin evaluation for both controllers."""
    def __init__(self, goal):
        self.goal = goal
        self.trace = []

    def observe(self, env):
        h, bilateral, floor, up, forces = env.metrics()
        skin = [env.d.sensordata[idx].sum() for idx in env.touch_ids]
        stable = bilateral and not floor and min(skin) > .10 and up > np.cos(np.deg2rad(20))
        self.trace.append((h, bool(stable), float(max(forces))))

    def result(self):
        h, stable, forces = np.array(self.trace).T
        error = np.abs(h - self.goal)
        return dict(goal_m=self.goal, final_height_m=float(h[-1]),
                    final_error_m=float(error[-1]), last_second_max_error_m=float(max(error[-HOLD_STEPS:])),
                    peak_side_force_N=float(max(forces)),
                    success=bool(np.all(stable[-HOLD_STEPS:]) and
                                 np.all(error[-HOLD_STEPS:] <= TOLERANCE)))


class GoalLift(LiftTask):
    def __init__(self, size, baseline=False, *, chassis_contact=False):
        super().__init__(box_model(size, chassis_contact))
        self.width, depth, height = size
        self.depth = depth
        self.z_contact = min(.61, height - .10)
        self.standoff = .27 + depth / 2
        if not baseline:
            self.open = self.pose(self.width / 2 + .12, -.445, self.z_contact, 0, self.seeds)

    def approach_goal(self, hook=None):
        for i in range(round(16 / DT)):
            x, y, _ = self.relative_box()
            heading = np.arctan2(x, -y)
            speed = np.clip(1.65 * (-y - self.standoff), 0, .25) * max(0., np.cos(heading))
            self.step(self.open * ramp(i * DT / 3), speed, np.clip(2.2 * heading, -.7, .7), hook)
            if i * DT > 4 and abs(y + self.standoff) < .012 and abs(heading) < .04:
                break
        for _ in range(12):
            self.step(self.open, hook=hook)

    def follow(self, goal, policy, hook=None, *, seconds=6, keep_going=None):
        if not np.isfinite(goal) or not .025 <= goal <= .18:
            raise ValueError("Supported goal interval: 0.025 to 0.18 m")
        score = Score(goal)
        x, y, _ = self.relative_box()
        # Aim a fixed distance behind the near face, independently of box depth.
        y += getattr(self, "grasp_bias", (self.standoff - .27) - .175)
        half = self.width / 2 - policy.closure_m
        grid = np.linspace(0, .30, 16)
        poses = []
        last = self.open
        for dz in grid:
            last = self.pose(half - dz * policy.extra_closure_per_m,
                             y + dz * policy.forward_per_m, self.z_contact + dz, x, last)
            poses.append(last)
        close = poses[0]
        ticks_near = ticks_touch = 0
        confirmed = lifting = False
        command_height = 0.
        steps = round(seconds / DT)
        for tick in count():
            if tick >= steps and (keep_going is None or not keep_going()):
                break
            t = tick * DT
            if not confirmed:
                near = [self.d.sensordata[idx] for idx in self.near_ids]
                ticks_near = ticks_near + 1 if all(np.any((v >= 0) & (v <= .08)) for v in near) else 0
                confirmed = ticks_near >= 2
            firm = all(self.d.sensordata[idx].sum() > .10 for idx in self.touch_ids)
            ticks_touch = ticks_touch + 1 if confirmed and firm else 0
            if not lifting and t >= 1.2 and ticks_touch >= 3:
                lifting = True
                self.lift_start_time = self.d.time
            if lifting:
                # Teacher's object-height feedback. Pause positive motion when a side loses touch.
                height = self.metrics()[0]
                rate = np.clip(policy.height_gain * (goal - height), -.035, .075)
                if not firm:
                    rate = min(0., rate)
                command_height = np.clip(command_height + DT * rate, 0., grid[-1])
                index = min(len(grid) - 2, int(command_height / grid[1]))
                fraction = (command_height - grid[index]) / grid[1]
                q = poses[index] + fraction * (poses[index + 1] - poses[index])
            else:
                q = self.open + (close - self.open) * ramp(t / .95)
            self.step(q, hook=hook)
            if tick < steps:
                score.observe(self)
        return dict(**score.result(), proximity_confirmed=bool(confirmed), lift_triggered=bool(lifting))
