"""CPU tests for the 16 v3.1 B intervention branches."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from harbor.teacher22.edge_control import correct
from harbor.teacher_review_v31.control import Control31, NAMES, AUDIT_NAMES, center_command
from tacdex.cartesian import protect_chassis


class Frozen(torch.nn.Module):
    def protected_mean(self, mean, adjust, obs):
        return protect_chassis(mean, adjust)

    def forward(self, obs):
        return self.protected_mean(obs["command"], obs["grasp_adjust"], obs)


class TestControl(unittest.TestCase):
    def setUp(self):
        n = len(NAMES)
        self.assertEqual(n, 16)
        ids = torch.arange(n)
        z = torch.zeros
        p = SimpleNamespace(q=z(n, 36), ctrl=z(n, 14), targets=z(n, 12),
                            limits=torch.tensor([[-2., 2.]]*12))
        f = SimpleNamespace(forearm_rotation=z(n, 2, 3, 3))
        f.forearm_rotation[:, :, 2, 0] = torch.tensor([1., -1.])
        env = SimpleNamespace(num_envs=n, ids=ids, ready=z(12), p=p, feedback=f,
                              auto_reset=False, episode_length_buf=ids)
        self.c = Control31(env, Frozen())
        self.obs = dict(context=z(n, 34), grasp_adjust=z(n, 23), geometry=z(n, 66),
                        kinematics=z(n, 144), teacher=z(n, 21), physical=z(n, 70),
                        cloud=z(n, 2, 128, 6), supported=torch.ones(n, 1, dtype=torch.bool),
                        command=z(n, 14))
        o = self.obs
        o["command"][:, 12:] = .4
        o["geometry"][:, 1] = -.6
        o["geometry"][:, 34] = -1.
        o["kinematics"][:, 0], o["kinematics"][:, 3] = .2, -.2
        o["kinematics"][:, 42:60] = torch.eye(3).flatten().repeat(2)
        a = o["grasp_adjust"]
        a[:, 7], a[:, 12], a[:, 14], a[:, 20] = -.6, .15, .1, 1.
        a[:, 15:18] = 1.

    def step(self, t=None, corrupt=False):
        c = self.c
        c.elapsed = None if t is None else torch.full_like(c.env.ids, t)
        c.features(self.obs)
        self.assertNotIn("protected_mean", vars(c.actor))
        c.gate = torch.ones_like(c.gate)
        a = c.act(self.obs, torch.ones_like(c.state))
        actual = protect_chassis(a.clamp(-1, 1), self.obs["grasp_adjust"])
        c.env.p.ctrl[:, :2] = c.wheels
        if corrupt:
            actual[1, 0] += .05
            actual[7, 12] += .10
            c.env.p.ctrl[11, 0] -= .25
        with patch("tacdex.edge.observe", return_value=(c.edge, c.face, None)):
            error, delta = c.after(actual, torch.zeros(16, dtype=torch.bool))
        if not corrupt:
            self.assertLessEqual(float(error.max()), 1e-6)
        self.assertEqual(c.audit.shape, (16, len(AUDIT_NAMES)))
        return a, error, delta

    def test_reference_and_protection(self):
        c = self.c
        for t in (None, -1, 100):
            a, error, delta = self.step(t)
            self.assertFalse(c.gate.any())
            self.assertFalse(delta.any())
        a, _, _ = self.step(0)
        self.assertEqual(a[1, 12:].tolist(), [0., 0.])
        self.assertEqual(a[5, 12:].tolist(), [0., 0.])
        torch.testing.assert_close(a[2, 12:], torch.tensor([.4, .2]))
        torch.testing.assert_close(a[3, 12:], torch.tensor([.2, .4]))
        self.assertTrue(torch.equal(a[:6, :12], c.base[:6, :12]))
        self.assertTrue(torch.equal(a[6:, 12:], c.base[6:, 12:]))
        self.obs["grasp_adjust"][:, 17] = .04
        self.step(1)
        self.assertAlmostEqual(c.request[3, 0].item(), .2)
        self.assertAlmostEqual(c.first[3, 0].item(), .04)
        _, error, _ = self.step(2, corrupt=True)
        torch.testing.assert_close(error[[1, 7, 11]], torch.tensor([.05, .10, .25]))

    def test_offsets_and_legacy_axes(self):
        for t in range(20):
            a, _, _ = self.step(t)
        c = self.c
        torch.testing.assert_close(c.state[6::2], torch.diag(torch.tensor([.008, .04, .01, .01, .005])))
        torch.testing.assert_close(c.state[7::2], -c.state[6::2])
        expected, _, _ = correct(
            c.base, self.obs["kinematics"], c.env.ready, c.env.p.limits,
            c.env.feedback.forearm_rotation[:, :, 2, 0].sign(),
            c.state[:, :2]/torch.tensor([.01, .05]),
            torch.atanh(c.state[:, :2]/torch.tensor([.01, .05])), c.gate)
        torch.testing.assert_close(a[6:10], expected[6:10])
        self.assertGreater(a[10, 2], 0)
        self.assertLess(a[12, 1], 0)
        self.assertGreater(a[14, 2], 0)
        self.assertLess(a[14, 8], 0)
        self.assertTrue(torch.equal(a[1, 12:], c.base[1, 12:]))
        self.obs["supported"].zero_()
        self.step(20)
        self.assertAlmostEqual(float(c.state[6, 0]), .007)
        for t in range(21, 25):
            self.step(t)
        self.assertAlmostEqual(float(c.state[10, 2]), .0075)
        self.obs["supported"].fill_(True)
        for t in range(25, 42):
            prev = c.state.clone()
            self.step(t)
            self.assertTrue((c.state.abs() <= prev.abs()).all())
            self.assertTrue(((c.state-prev).abs() <= c.rate+1e-7).all())
        self.assertFalse(c.state.any())
        self.assertFalse(c.gate.any())

    def test_non_transport_and_phase(self):
        self.obs["cloud"][:, 1, :, 2] = -.25
        self.assertFalse(self.step(0)[2].any())
        self.obs["cloud"].zero_()
        self.obs["geometry"][:, 34] = -.62
        self.assertFalse(self.step(0)[2].any())
        self.obs["geometry"][:, 34] = -1.
        self.obs["grasp_adjust"][:, 20] = 0.
        self.assertFalse(self.step(0)[2][:6].any())

    def test_center_signs(self):
        xy = torch.tensor([[0., -.6]]).repeat(4, 1)
        goal = xy + torch.tensor([[.4, 0.], [-.4, 0.], [0., -.3], [0., .3]])
        action = center_command(xy, goal, torch.zeros(4), torch.zeros_like(xy))
        self.assertGreater(action[0, 1], 0)
        self.assertLess(action[1, 1], 0)
        self.assertGreater(action[2, 0], 0)
        self.assertLess(action[3, 0], 0)
        self.assertTrue((action.abs() <= 1.).all())


if __name__ == "__main__":
    unittest.main()
