"""Replays use wxyz quaternions and forward -Y."""
import unittest
import numpy as np
from . import entry_audit as entry


class TestEntry(unittest.TestCase):
    def test_quadrants_and_face_symmetry(self):
        yaw = np.array([0, .9, np.pi/2, -1.7, np.pi])
        q = np.zeros((1, len(yaw), 7))
        q[0, :, 3] = np.cos(yaw/2)
        q[0, :, 6] = np.sin(yaw/2)
        q[0, :, :2] = [3., 4.]
        box = np.zeros((1, len(yaw), 12))
        box[0, :, 0] = 3.+.6*np.sin(yaw)
        box[0, :, 1] = 4.-.6*np.cos(yaw)
        phase = yaw + np.arange(len(yaw))*np.pi/2 + .026
        box[0, :, 3] = np.cos(phase)
        box[0, :, 6] = np.sin(phase)
        r,a,f = entry.pose_errors(q, box)
        np.testing.assert_allclose(r, .6)
        np.testing.assert_allclose(a, 0, atol=1e-6)
        np.testing.assert_allclose(f, .026)
        box[0, 0, 1] = 4.6
        self.assertAlmostEqual(entry.pose_errors(q, box)[1][0, 0], np.pi)

    def test_no_post_contact_or_post_fault_credit(self):
        n, m = 11, 5
        q = np.zeros((n,m,7))
        q[:,:,3] = 1
        box = np.zeros((n,m,12))
        box[:,:,1] = -.6
        box[:,:,3] = 1
        x = dict(qpos=q, box_pose_50hz=box, steps=np.array([11,11,4,11,11]),
                 armor_impulse_Ns=np.zeros((n,m,9,2)))
        for name in ["tipped", "dropped", "wrist_end_N", "chassis_hit_50hz"]:
            x[name] = np.zeros((n,m))
        x["armor_impulse_Ns"][6,:,:2,0] = 1
        x["armor_impulse_Ns"][4,0,:2,0] = 1
        x["dropped"][4,1] = 1
        x["wrist_end_N"][6,3] = 1
        out = entry.evaluate(x)
        self.assertEqual(out["aligned"].tolist(), [-1,-1,-1,4,4])
        self.assertEqual(out["dual"].tolist(), [4,-1,-1,-1,6])
        self.assertEqual(out["then_dual"].tolist(), [-1,-1,-1,-1,6])

    def test_discontinuous(self):
        m = np.ones((10, 2), dtype=bool)
        m[[2,7], 0] = False
        m[4, 1] = False
        self.assertEqual(entry.first_window(m).tolist(), [-1, 9])
