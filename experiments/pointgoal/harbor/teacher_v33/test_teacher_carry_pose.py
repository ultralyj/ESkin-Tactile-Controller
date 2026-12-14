import unittest

import numpy as np

from .teacher_carry_pose import as_rigid, base_rotation


class CarryPoseTests(unittest.TestCase):
    def test_rotates_about_axle(self):
        r = np.sqrt(.5)
        start = np.array([[2., 3., .25, 1., 0., 0., 0.]])
        end = np.array([[3., 5., .25, r, 0., 0., r]])
        pose = np.array([[3.,3.,.45,*np.eye(3).flatten()]])
        after = as_rigid(start,end,pose)
        np.testing.assert_allclose(after[0,:3],[3.,6.,.45],atol=1.e-12)
        np.testing.assert_allclose(after[0,3:].reshape(3,3),[[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]],atol=1.e-12)
        np.testing.assert_allclose(as_rigid(end,start,after),pose,atol=1.e-12)

    def test_sign_symmetry_and_malformed_rotation(self):
        q = np.array([[.5,.5,-.5,.5]])
        np.testing.assert_allclose(base_rotation(q),base_rotation(-q))
        with self.assertRaises(ValueError):
            base_rotation(np.zeros((1,4)))


if __name__=="__main__":
    unittest.main()
