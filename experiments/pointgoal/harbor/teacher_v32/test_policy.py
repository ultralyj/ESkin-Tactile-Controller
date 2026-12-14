"""3.2.1 intervention durations and reset history."""
import unittest
from unittest.mock import patch

import torch
from harbor.teacher_review_v31 import test_control
from .policy import Control32


class Timing(unittest.TestCase):
    def setUp(self):
        sample = test_control.TestControl()
        sample.setUp()
        self.c = Control32(sample.c.env, sample.c.actor)
        self.o = sample.obs
        self.o["skin"] = torch.ones(16,44)

    def test_duration(self):
        changes = torch.zeros(16)
        for i in range(102):
            self.c.features(self.o)
            cmd = self.c.act(self.o,torch.arange(16)%6 if i==0 else None)
            torch.testing.assert_close(cmd[:,:13],self.o["command"][:,:13])
            changes += (cmd[:,13] != self.o["command"][:,13]).float()
        self.assertEqual(changes[:6].tolist(),[0,10,10,25,25,100])

    def test_reset(self):
        c = self.c
        c.features(self.o)
        c.act(self.o,torch.arange(16)%6)
        c.env.p.ctrl[:,:2].copy_(c.wheels)
        done = torch.arange(16)%2==0
        with patch("tacdex.edge.observe",return_value=(c.edge,c.face,None)):
            c.after(c.expected,done)
        self.assertFalse(c.history[done].any())
        self.assertTrue(c.history[~done].any())
        self.assertFalse(c.left[done].any())
        self.o["supported"].zero_()
        c.features(self.o)
        self.assertFalse(c.ready_mask.any())
