"""CPU checks for the PointGoal v2.2 teacher signals."""

from types import SimpleNamespace
import unittest

import torch

from harbor.teacher22.signals import EXTRA_DIM, extended, transport_bonus


class SignalsTest(unittest.TestCase):
    def setUp(self):
        n = 10
        p = SimpleNamespace(
            base=0, box=1, pos=torch.zeros(n, 2, 3),
            rot=torch.eye(3).repeat(n, 2, 1, 1), v=torch.zeros(n, 26),
            ctrl=torch.zeros(n, 14), targets=torch.zeros(n, 12),
            fields={"body_mass": torch.ones(n, 2)},
            armor=SimpleNamespace(tensor=torch.zeros(n, 9, 2)),
        )
        self.truth = torch.zeros(n, 21)
        self.truth[:, 15:17] = 0.5
        self.env = SimpleNamespace(
            p=p, cfg=dict(dt=0.002, decimation=10),
            size=torch.tensor([[0.45, 0.35, 0.6]]).repeat(n, 1),
            cached=dict(teacher=self.truth, proprio=torch.zeros(n, 47)),
            episode_length_buf=torch.ones(n, dtype=torch.long),
            chassis_touched=torch.zeros(n, dtype=torch.bool),
            endpoint_touched=torch.zeros(n, dtype=torch.bool),
        )
        self.metrics = dict(height_m=torch.full((n,), 0.2), log_error=torch.ones(n),
                            dropped=torch.zeros(n, dtype=torch.bool),
                            tipped=torch.zeros(n, dtype=torch.bool))
        self.prev = torch.full((n,), 1.1)

    def test_physical_units_and_reset_mask(self):
        env = self.env
        p = env.p
        p.rot[0, 1] = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        p.v[0, -6] = 2
        p.v[0, 2] = 0.3
        p.fields["body_mass"][0, 1] = 1.3
        p.armor.tensor[:, 0] = torch.tensor([0.4, 0.1])
        self.truth[:, 19] = -0.02
        env.episode_length_buf[1] = 0
        p.ctrl[0, 0] = -5
        p.ctrl[0, 2] = 0.2
        p.targets[0, 0] = 0.5
        env.cached["proprio"][0, 0] = 0.12
        x = extended(env, env.cached)
        self.assertEqual(x.shape, (10, EXTRA_DIM))
        self.assertEqual(x.dtype, torch.float32)
        torch.testing.assert_close(x[0, :4], torch.tensor([0.45, 0.35, 0.6, 1.3]))
        torch.testing.assert_close(x[0, 8:11], torch.tensor([0., -2., 0.]))
        torch.testing.assert_close(x[0, [20, 24, 25, 42, 44, 46, 58]],
                                   torch.tensor([0.3, 2., 0.5, -0.2, -0.5, 0.3, 0.08]))
        self.assertEqual(x[1, 24:44].count_nonzero().item(), 0)
        env.goal = env.score_world = env.prev_error = torch.tensor(float("nan"))
        torch.testing.assert_close(x, extended(env, env.cached))

    def test_gate_requires_clean_bilateral_support(self):
        self.truth[0, 15:17] = torch.tensor([0.9, -0.1])
        self.truth[1, 15:17] = 0.25
        self.truth[2, 15:17] = 0
        self.truth[2, 17:19] = 4
        self.metrics["height_m"][3] = 0.005
        self.env.chassis_touched[4] = True
        self.env.endpoint_touched[5] = True
        self.metrics["tipped"][6] = True
        self.metrics["dropped"][7] = True
        self.truth[8, 15] = 0.09
        bonus = transport_bonus(self.env, self.metrics, self.prev)
        torch.testing.assert_close(bonus, torch.tensor([0.] * 9 + [0.025]))

    def test_no_idle_credit_signed_progress_and_slip(self):
        self.prev[:5] = torch.tensor([1., 0.8, 1.02, 1., 1.])
        self.truth[3, 19] = -0.10
        self.truth[4, 20] = -0.055
        self.env.p.v[2, -4] = -0.15  # Controlled descent, no relative slip.
        bonus = transport_bonus(self.env, self.metrics, self.prev)
        torch.testing.assert_close(bonus[:5], torch.tensor([0., -0.025, 0.01, -0.005, -0.0025]))


if __name__ == "__main__":
    unittest.main()
