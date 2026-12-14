"""Native MuJoCo regression for the D435 shells and physical touch sensors."""

import unittest

import mujoco
import numpy as np

from tacdex.model import build_model
from tacdex.skin_sensors import NativeSkin


REGION_PREFIXES = (
    "front_", "back_", "left_upper_", "right_upper_", "left_lower_", "right_lower_",
)
TARGETS = (
    "front_r2_s2_c06", "back_r3_s2_c06", "left_upper_outside_1_s1_c06",
    "right_upper_outside_1_s1_c06", "left_lower_outside_1_s1_c06",
    "right_lower_outside_1_s1_c06",
)
SHELLS = ("top0", "top1", "bottom_v0", "bottom2_v0")


class ContactScene:
    def __init__(self, kind):
        self.model, _ = build_model(kind=kind, sensors=True)
        model = self.model
        self.data = mujoco.MjData(model)
        self.carton = model.geom("carton").id
        address = int(model.joint("box_joint").qposadr[0])
        self.pose = self.data.qpos[address:address + 7]
        mujoco.mj_forward(model, self.data)
        self.sensors = tuple(
            model.sensor(i) for i in range(model.nsensor)
            if model.sensor_type[i] == mujoco.mjtSensor.mjSENS_TOUCH
        )
        self.addresses = np.array([sensor.adr[0] for sensor in self.sensors], dtype=int)
        self.sites = np.array([sensor.objid[0] for sensor in self.sensors], dtype=int)
        self.names = tuple(sensor.name for sensor in self.sensors)
        self.pads = np.array([model.geom("pad_" + name).id for name in self.names])

    def place(self, position, quaternion=(1, 0, 0, 0)):
        self.pose[:3] = position
        self.pose[3:] = quaternion
        mujoco.mj_forward(self.model, self.data)
        return self.data.sensordata[self.addresses]

    def press(self, index, support_radius):
        site = self.sites[index]
        pad = self.pads[index]
        rotation = self.data.site_xmat[site]
        quaternion = np.empty(4)
        mujoco.mju_mat2Quat(quaternion, rotation)
        distance = self.model.geom_size[pad, 0] + support_radius - .00075
        position = self.data.geom_xpos[pad] + distance * rotation.reshape(3, 3)[:, 2]
        return self.place(position, quaternion)

    def carton_contacts(self):
        contacts = {}
        force = np.empty(6)
        for i, contact in enumerate(self.data.contact):
            first, second = contact.geom
            if self.carton not in (first, second) or contact.efc_address < 0:
                continue
            mujoco.mj_contactForce(self.model, self.data, i, force)
            other_geom = second if first == self.carton else first
            contacts[other_geom] = contacts.get(other_geom, 0.) + force[0]
        return contacts


class RobotSkinBoxTests(unittest.TestCase):
    def test_native_carton_shapes(self):
        for kind, shape, axis in (
            ("box", mujoco.mjtGeom.mjGEOM_BOX, 2),
            ("cylinder", mujoco.mjtGeom.mjGEOM_CYLINDER, 1),
            ("sphere", mujoco.mjtGeom.mjGEOM_SPHERE, 0),
        ):
            with self.subTest(kind=kind):
                scene = ContactScene(kind)
                model = scene.model
                self.assertEqual(model.geom_type[scene.carton], shape)
                self.assertEqual(int(model.geom_contype[scene.carton]) & 5, 5)
                for side in "lr":
                    for shell in SHELLS:
                        part = f"{side}_RML63-B-D435_{shell}"
                        visual = model.geom(f"cover_{part}").id
                        collision = model.geom(f"contact_{part}_0").id
                        self.assertEqual(model.geom_bodyid[visual], model.geom_bodyid[collision])
                        self.assertEqual(model.geom_contype[visual], 0)
                        self.assertNotEqual(model.geom_contype[collision] | model.geom_conaffinity[collision], 0)
                self.assertEqual(len(scene.names), 1072)
                self.assertEqual(len(set(scene.addresses)), 1072)
                self.assertEqual(len(set(scene.pads)), 1072)
                self.assertEqual(len(set(scene.sites)), 1072)
                for prefix, expected in zip(REGION_PREFIXES, (192, 208, 224, 224, 112, 112)):
                    self.assertEqual(sum(name.startswith(prefix) for name in scene.names), expected)
                np.testing.assert_array_equal(model.site_bodyid[scene.sites], model.geom_bodyid[scene.pads])
                index = scene.names.index("left_lower_outside_1_s1_c06")
                loads = scene.press(index, model.geom_size[scene.carton, axis])
                self.assertGreater(scene.carton_contacts().get(scene.pads[index], 0.), 0.)
                self.assertGreater(loads[index], 0.)
                np.testing.assert_array_equal(scene.place((3, 3, 3)), 0.)

        # Check each region with a box small enough to separate adjacent contacts.
        scene = ContactScene("box")
        scene.model.geom_size[scene.carton] = .003
        for name in TARGETS:
            with self.subTest(sensor=name):
                index = scene.names.index(name)
                loads = scene.press(index, .003)
                self.assertGreater(scene.carton_contacts().get(scene.pads[index], 0.), 0.)
                np.testing.assert_array_equal(np.flatnonzero(loads > 0.), [index])
                np.testing.assert_array_equal(scene.place((3, 3, 3)), 0.)

    def test_isolated_channels_and_bare_shell(self):
        scene = ContactScene("sphere")
        model = scene.model
        # Use the same free-jointed carton and collision mask with a tip smaller than one taxel.
        radius = .003
        model.geom_size[scene.carton, 0] = radius
        # Probe shell hull vertices until a physical force is supported without loading a pad.
        self.assertTrue(self.find_bare_shell(scene, radius))

        # Temporarily mask other geoms to check each address, including recessed taxels.
        model.geom_contype[scene.carton] = 4
        model.geom_conaffinity[scene.carton] = 0
        other_geoms = np.ones(model.ngeom, dtype=bool)
        other_geoms[scene.pads] = False
        model.geom_conaffinity[other_geoms] &= ~4
        for i, name in enumerate(scene.names):
            with self.subTest(sensor=name):
                loads = scene.press(i, radius)
                contacts = scene.carton_contacts()
                self.assertEqual(set(contacts), {scene.pads[i]})
                self.assertGreater(contacts[scene.pads[i]], 0.)
                np.testing.assert_array_equal(np.flatnonzero(loads > 0.), [i])
        np.testing.assert_array_equal(scene.place((3, 3, 3)), 0.)

    @staticmethod
    def find_bare_shell(scene, radius):
        model = scene.model
        for geom in range(model.ngeom):
            if not model.geom(geom).name.startswith("contact_l_RML63-B-D435_bottom_v0_"):
                continue
            mesh = model.geom_dataid[geom]
            first = model.mesh_vertadr[mesh]
            vertices = model.mesh_vert[first:first + model.mesh_vertnum[mesh]]
            rotation = scene.data.geom_xmat[geom].reshape(3, 3)
            origin = scene.data.geom_xpos[geom].copy()
            offsets = vertices - vertices.mean(axis=0)
            for vertex, offset in zip(vertices, offsets):
                length = np.linalg.norm(offset)
                if not length:
                    continue
                probe = vertex + (radius - .001) * offset / length
                loads = scene.place(origin + rotation @ probe)
                if scene.carton_contacts().get(geom, 0.) > 0. and not loads.any():
                    return True
        return False

    def test_native_skin_publishes_native_touch(self):
        scene = ContactScene("sphere")
        scene.model.geom_size[scene.carton, 0] = .003
        skin = NativeSkin(scene.model)
        skin.reset(scene.data)
        self.assertCountEqual(skin.layout.full_names, scene.names)
        full_order = [scene.names.index(name) for name in skin.layout.full_names]
        arm_order = [scene.names.index(name) for name in skin.layout.arm_touch_names]
        self.assertEqual(len(set(arm_order)), 672)
        self.assertFalse(skin.read(scene.data).ready)
        for name in TARGETS:
            index = scene.names.index(name)
            loads = scene.press(index, .003)
            self.assertGreater(loads[index], 0.)
            np.testing.assert_array_equal(skin.full_forces(scene.data), loads[full_order])
            for _ in range(skin.layout.period):
                skin.substep(scene.data)
            frame = skin.read(scene.data)
            self.assertTrue(frame.ready)
            np.testing.assert_allclose(frame.force_N, loads[arm_order])
            np.testing.assert_array_equal(frame.valid, loads[arm_order] > 0.)
            scene.place((3, 3, 3))
            for _ in range(skin.layout.period):
                skin.substep(scene.data)
            np.testing.assert_array_equal(skin.read(scene.data).force_N, 0.)


if __name__ == "__main__":
    unittest.main()
