"""CPU checks for the 3.3 support controller."""
import unittest
from unittest.mock import patch

import torch
from harbor.teacher_review_v31 import test_control
from .policy import Control32, Model, AUDIT_NAMES


class Support(unittest.TestCase):
    def setUp(self):
        sample = test_control.TestControl()
        sample.setUp()
        self.c = Control32(sample.c.env, sample.c.actor)
        self.o = sample.obs
        self.o["skin"] = torch.ones(16, 44)
        self.o["skin"][:, 43] = 0.
        self.o["geometry"][:, 8] = 1.
        self.ids = torch.arange(16) % 6

    def step(self, choices=None, done=None):
        c = self.c
        c.features(self.o)
        action = c.act(self.o, choices)
        c.env.p.ctrl[:, :2].copy_(c.wheels)
        if done is None:
            done = torch.zeros(16, dtype=torch.bool)
        with patch("tacdex.edge.observe", return_value=(c.edge, c.face, None)):
            guard, _ = c.after(c.expected, done)
        self.assertLessEqual(guard.max().item(), 1e-6)
        self.assertEqual(c.audit.shape[1], len(AUDIT_NAMES))
        torch.testing.assert_close(c.audit[:, 14], c.audit[:, 24])
        return action

    def test_early_and_ground(self):
        self.o["grasp_adjust"][:, 20] = 0
        self.o["cloud"][6:, 1, :, 2] = -.25
        action = self.step(self.ids)
        self.assertTrue(self.c.arm_gate[1:6].all())
        self.assertFalse(self.c.drive_gate.any())
        self.assertTrue(torch.equal(action[:, 12:], self.c.base[:, 12:]))
        self.assertTrue(torch.equal(action[6:], self.c.base[6:]))
        self.assertTrue(torch.equal(action[0], self.c.base[0]))
        logits, value = Model()(self.c.history)
        self.assertEqual(logits.shape, (16, 6))
        self.assertTrue(value.isfinite().all())

    def test_duration_and_retrigger(self):
        changes = torch.zeros(16)
        for _ in range(90):
            action = self.step(self.ids)
            self.assertTrue(torch.equal(action[:, 12], self.c.base[:, 12]))
            self.assertTrue(torch.equal(action[self.ids != 5, 13], self.c.base[self.ids != 5, 13]))
            changes += (self.c.audit[:, 14] > 1e-6)
        self.assertEqual(changes[:6].tolist(), [0, 34, 44, 44, 59, 74])
        self.assertFalse(self.c.state.any())
        self.assertFalse(self.c.ready_mask[self.ids != 0].any())

    def test_tilt_and_slip(self):
        for _ in range(5):
            self.step()
        self.o["geometry"][3, 10] = .1
        self.o["geometry"][9, 10] = -.1
        self.o["geometry"][4, 2] -= .016
        for _ in range(5):
            a = self.step(self.ids)
        self.assertGreater(a[3, 2], a[3, 8])
        self.assertLess(a[9, 2], a[9, 8])
        self.assertGreater(self.c.state[4, 0], self.c.state[10, 0])
        self.assertFalse(self.c.state[:, [1, 3]].any())

    def test_unload_and_reset(self):
        for _ in range(15):
            self.step(self.ids)
        self.o["supported"].zero_()
        for _ in range(20):
            before = self.c.state.abs()
            self.step(self.ids)
            self.assertFalse(self.c.ready_mask.any())
            self.assertTrue((self.c.state.abs() <= before).all())
            self.assertFalse(self.c.drive_gate.any())
        self.assertFalse(self.c.state.any())
        done = torch.arange(16) % 2 == 1
        self.step(done=done)
        self.assertFalse(self.c.history[done].any())
        self.assertTrue(self.c.history[~done].any())
        self.assertFalse(self.c.used[done].any())
        self.o["supported"].fill_(True)
        self.step()
        self.assertTrue(self.c.ready_mask[done].all())
        self.assertFalse(self.c.ready_mask[(self.ids != 0) & ~done].any())


if __name__ == "__main__":
    unittest.main()
