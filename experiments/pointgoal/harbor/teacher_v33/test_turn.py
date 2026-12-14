"""Verify that a deferred allow command preserves the complete original maneuver."""
import unittest
from unittest.mock import patch
import torch

from . import test_hold
from .turn import Window, NAMES


def fixture():
    base = test_hold.TestHold()
    base.setUp()
    base.c.env.episode_length_buf = torch.zeros_like(base.c.env.ids)
    return base.c, base.obs


def advance(c, obs, window, action):
    c.features(obs)
    choose = lambda x: torch.full_like(c.env.ids, action)
    request = window.act(c, obs, choose) if window is not None else choose(None)
    output = c.act(obs, request)
    c.env.p.ctrl[:, :2] = c.wheels
    c.env.p.ctrl[:, 2:] += (2*output[:, :12]-c.env.p.ctrl[:, 2:]).clamp(-.032, .032)
    with patch("tacdex.edge.observe", return_value=(c.edge, c.face, None)):
        c.after(c.expected, torch.zeros_like(c.env.ids, dtype=torch.bool))
    c.env.episode_length_buf += 1
    return output


class TurnTests(unittest.TestCase):
    def test_match_existing_mode(self):
        a, obs = fixture()
        b, other = fixture()
        w = Window(b.env.ids)
        for i in range(38):
            for data in (obs, other):
                data["context"][:, 28] = .25 if i < 8 else .12
                data["context"][:, 31] = .55 if i < 16 else .16
            ref, late = advance(a, obs, None, 2), advance(b, other, w, 2)
            self.assertTrue(torch.equal(ref, late))
            self.assertTrue(torch.equal(a.arm_gate, b.arm_gate))
        self.assertTrue((w.at == 8).all())
        self.assertEqual(w.x.shape, (16, len(NAMES)))

    def test_veto_is_final(self):
        c, obs = fixture()
        w = Window(c.env.ids)
        for i in range(10):
            out = advance(c, obs, w, 2 if i else 0)
            self.assertTrue(torch.equal(out, c.base))
        self.assertTrue((w.choices == 0).all())
        self.assertTrue((w.at == 0).all())

    def test_five_frames_lost(self):
        c, obs = fixture()
        w = Window(c.env.ids)
        obs["context"][:, 28] = .5
        advance(c, obs, w, 2)
        obs["supported"].zero_()
        for i in range(5):
            advance(c, obs, w, 2)
        obs["context"][:, 28] = .12
        obs["supported"].fill_(1)
        self.assertTrue(torch.equal(advance(c, obs, w, 2), c.base))
        self.assertTrue((w.at < 0).all())


if __name__ == "__main__":
    unittest.main()
