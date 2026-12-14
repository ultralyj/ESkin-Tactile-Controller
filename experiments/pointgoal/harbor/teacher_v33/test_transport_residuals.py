"""Ensure pose diagnostics cannot credit the wrong time or a synthetic state."""
import unittest

import numpy as np
import torch

from .transport_residuals import best_tick, snapshots, diagnostics


class TransportResidualTests(unittest.TestCase):
    def setUp(self):
        self.contact = np.ones((70, 4, 2))
        self.height = np.full(70, .12)
        self.error = np.ones(70)
        self.error[[18, 26, 30, 45, 49, 50, 61]] = [.001, .003, .04, .06, .01, .005, .007]
        self.pos = np.zeros((70, 3))
        self.pos[28:, 0] = .01

    def pick(self, switch=20, bad=49):
        return best_tick(self.contact, self.height, self.error, self.pos, switch, bad)

    def test_strictly_before_incident(self):
        self.assertEqual(self.pick(), 30)
        self.assertIsNone(self.pick(bad=28))
        self.assertEqual(self.pick(bad=-1), 50)
        self.assertIsNone(self.pick(switch=50))

    def test_contiguous_and_two_sided(self):
        self.contact[25, [0, 2], 1] = 0
        self.assertIsNone(self.pick())
        self.assertEqual(self.pick(bad=51), 50)
        self.height[49] = .05
        self.assertIsNone(self.pick(bad=51))

    def test_no_pre_motion_sample(self):
        self.pos.fill(0)
        self.pos[:, 1] = 1
        self.assertIsNone(self.pick())
        self.assertIsNone(self.pick(switch=-1))

    def test_height_is_not_horizontal_alignment(self):
        pts = torch.tensor([[[0., 0., 0.], [.2, 0., 0.], [0., .1, 0.]]], dtype=torch.float64)
        c = pts.new_tensor([[.01, 0., -.12]])
        g = torch.zeros_like(c)
        rot = torch.eye(3, dtype=c.dtype)[None]
        values = snapshots(pts, pts, c, rot, g, rot)
        self.assertAlmostEqual(values["z"][0], .01)
        self.assertAlmostEqual(values["xy"][0], .12)
        self.assertAlmostEqual(values["actual"][0], np.hypot(.01, .12))
        self.assertLess(values["xyz"][0], 1.e-12)
        self.assertLess(values["exact"][0], 1.e-12)
        self.assertEqual(diagnostics([]), dict(n=0))


if __name__ == "__main__":
    unittest.main()
