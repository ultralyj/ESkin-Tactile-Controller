"""The timing variants can never select a rejected arm controller."""
import unittest
from unittest.mock import patch

import torch

from . import test_hold
from .hold import Hold
from .timing import Timed


class TimingTests(unittest.TestCase):
    def setUp(self):
        fixture = test_hold.TestHold()
        fixture.setUp()
        self.obs = fixture.obs
        self.c = Timed(fixture.c.env, fixture.c.actor)
        self.ids = fixture.ids

    def step(self, distance, first=False, done=False):
        self.obs["context"][:, 28] = distance
        c = self.c
        c.features(self.obs)
        action = c.act(self.obs, self.ids if first else None)
        self.assertFalse((c.choice > 2).any())
        self.assertTrue(torch.equal(c.base[:, 12], action[:, 12]))
        c.env.p.ctrl[:, :2] = c.wheels
        c.env.p.ctrl[:, 2:] += (2*action[:, :12]-c.env.p.ctrl[:, 2:]).clamp(-.032, .032)
        with patch("tacdex.edge.observe", return_value=(c.edge, c.face, None)):
            error, _ = c.after(c.expected, torch.full_like(c.used, done))
        self.assertLessEqual(float(error.max()), 1e-6)
        return c.drive_gate[:6].tolist()

    def test_progression(self):
        for i, (distance, active) in enumerate(((.3, 0), (.21, 1), (.15, 2), (.095, 3), (.05, 4), (.25, 4))):
            gates = self.step(distance, first=i == 0)
            self.assertEqual(gates, [False,False]+[True]*active+[False]*(4-active))
            if i:
                self.assertTrue(self.c.arm_gate[self.ids != 0].all())
        self.step(.04, done=True)
        self.assertFalse(self.c.enabled.any() or self.c.schedule.any() or self.c.phase.any())

    def test_hold_reference(self):
        ref = Hold(self.c.env, self.c.actor)
        self.obs["context"][:, 28] = .2
        for c in (self.c, ref):
            c.features(self.obs)
        mode = torch.where(self.ids >= 3, 1, self.ids)
        self.assertTrue(torch.equal(self.c.act(self.obs, self.ids), ref.act(self.obs, mode)))
        self.assertTrue(torch.equal(self.c.hold, ref.hold))

    def test_cannot_rearm(self):
        self.step(.21, first=True)
        self.obs["supported"].zero_()
        for _ in range(5):
            self.step(.04)
        self.obs["supported"].fill_(1.)
        self.assertEqual(self.step(.05), [False]*6)
        self.assertFalse(self.c.arm_gate.any())


if __name__ == "__main__":
    unittest.main()
