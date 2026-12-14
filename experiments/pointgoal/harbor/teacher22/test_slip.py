"""v2.2.4 CPU invariants for feedback isolation, reset and saturation."""
import unittest
from types import SimpleNamespace

import torch

from .slip import PROFILES, configure_grasp, grip_step, lower_reference, rate_step


class SlipTests(unittest.TestCase):
    def setUp(self):
        self.action = torch.zeros(2, 14)
        self.action[:, 12:] = torch.tensor([.3, -.1])
        self.state = torch.zeros(2, 3)
        kin = torch.zeros(2, 145)
        kin[:, 0], kin[:, 3] = -.2, .2
        kin[:, 42:60] = torch.eye(3).flatten().repeat(2)
        phys = torch.zeros(2, 70)
        phys[:, 2], phys[:, 4], phys[:, 7] = .6, .43, 1.
        teacher = torch.zeros(2, 21)
        teacher[:, 19:21] = -.1
        self.obs = dict(kinematics=kin, physical=phys, teacher=teacher,
                        supported=torch.tensor([[True], [False]]))
        self.loads = torch.full((2, 2), 10.)

    def step(self, mode):
        policy = torch.tensor([PROFILES[mode]]*2)
        y, self.state, mask = grip_step(self.action, self.obs, torch.zeros(12),
                                       torch.tensor([[-2., 2.]]*12), self.state, policy,
                                       self.loads, torch.tensor([[1., -1.]]*2))
        torch.testing.assert_close(y[:, 12:], self.action[:, 12:], atol=0, rtol=0)
        torch.testing.assert_close(y[1], self.action[1], atol=0, rtol=0)
        return y, mask

    def test_no_action_before_supported(self):
        self.obs["supported"].zero_()
        for mode in PROFILES:
            y, mask = self.step(mode)
            self.assertFalse(mask.any())
            torch.testing.assert_close(y, self.action, atol=0, rtol=0)

    def test_lowering_only_changes_vertical_reference(self):
        original = torch.tensor([[.058, .115, .082, .1, -1.72, 2.60]]).expand(2, -1)
        adjusted = lower_reference(original, torch.tensor([0., .08]))
        expected = original.clone()
        expected[1, 2] -= .08
        torch.testing.assert_close(adjusted, expected)
        self.assertTrue(torch.equal(original[0], original[1]))
        for lower in (0., .5, 1.):
            self.assertAlmostEqual(float((adjusted[1, 2]-original[1, 2])*lower), -.08*lower)

    def test_contact_reset(self):
        y, _ = self.step("both")
        self.assertGreater(y[0, 0], 0)
        self.assertLess(y[0, 6], 0)
        self.obs["supported"].zero_()
        self.assertTrue(self.step("both")[1][0])
        self.loads[0, 0] = 0
        y, mask = self.step("both")
        self.assertFalse(mask.any())
        self.assertFalse(self.state.any())
        torch.testing.assert_close(y, self.action, atol=0, rtol=0)

    def test_geometry_is_per_world_and_uses_existing_ramps(self):
        a = torch.tensor([[.058, .115, .082, .1, -1.72, 2.60]])
        p = torch.tensor([[.086, .094, .025, .011, .410, 1.21]])
        fb = SimpleNamespace(armor_profile=a.expand(4, -1), profile=p.expand(4, -1))
        configure_grasp(fb, ["F", "g2"], 2)
        torch.testing.assert_close(fb.profile[:2], p.expand(2, -1))
        torch.testing.assert_close(fb.armor_profile[:2], a.expand(2, -1))
        torch.testing.assert_close(fb.armor_profile[2]-a[0], torch.tensor([0., -.03, -.04, 0., 0., 0.]))
        torch.testing.assert_close(fb.profile[3]-p[0], torch.tensor([0., 0., .03, 0., 0., 0.]))

    def test_saturation_and_ground(self):
        for _ in range(100):
            y, _ = self.step("both")
        torch.testing.assert_close(self.state[0], torch.tensor([1., .026, .55]))
        self.assertTrue(y.abs().max() <= 1)
        self.obs["physical"][:, 4] = .31
        self.obs["supported"].zero_()
        self.assertFalse(self.step("both")[1].any())
        self.assertFalse(self.state.any())

    def test_feedback_only_is_exact(self):
        self.action[:, :12] = torch.randn(2, 12).clamp(-1, 1)
        for mode in ("F", "repeat"):
            y, _ = self.step(mode)
            torch.testing.assert_close(y, self.action, rtol=0, atol=0)

    def test_relaxes_above_force_target(self):
        self.loads.fill_(75)
        y, _ = self.step("light")
        self.assertLess(y[0, 0], 0)
        self.assertGreater(y[0, 6], 0)

    def test_carry_rate_is_in_radians_and_does_not_touch_chassis(self):
        self.obs["context"] = torch.zeros(2, 34)
        self.obs["proprio"] = torch.zeros(2, 47)
        self.obs["context"][:, 28] = .20
        self.action[:, :6], self.action[:, 6:12] = .8, -.9
        args = (self.action, self.obs, torch.zeros(12), torch.tensor([[-2., 3.]]*12),
                torch.tensor([[.4, .1], [-1., .0]]), torch.tensor([True, True]))
        torch.testing.assert_close(rate_step(*args), self.action)
        self.obs["context"][:, 4] = 1
        y = rate_step(*args)
        torch.testing.assert_close(y[0, :6]*3, torch.full((6,), .008))
        torch.testing.assert_close(y[0, 6:12]*2, torch.full((6,), -.008))
        torch.testing.assert_close(y[:, 12:], self.action[:, 12:], atol=0, rtol=0)
        torch.testing.assert_close(y[1], self.action[1], atol=0, rtol=0)
        self.obs["context"][:, 28] = .09
        torch.testing.assert_close(rate_step(*args), self.action)
        self.obs["context"][:, 28] = .20
        args[-1].zero_()
        torch.testing.assert_close(rate_step(*args), self.action)


if __name__ == "__main__":
    unittest.main()
