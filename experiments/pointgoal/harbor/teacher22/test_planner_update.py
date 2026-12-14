"""CPU contract tests for PointGoal v2.2 planner tuning."""

from types import SimpleNamespace
import unittest

import torch
from torch import nn

from tacdex.cartesian import CartesianModel, WristPlanner
from harbor.teacher22.planner_update import configure


def algorithm(actor):
    return SimpleNamespace(get_policy=lambda: actor, optimizer=torch.optim.Adam(actor.parameters(), lr=5e-5))


class PlannerUpdateTest(unittest.TestCase):
    def test_selection_and_actual_adam_steps(self):
        for mode in ("frozen", "heads", "full"):
            with self.subTest(mode=mode):
                actor = nn.Linear(1, 1)
                actor.planner = WristPlanner().requires_grad_(False)
                alg = algorithm(actor)
                stats = configure(alg, mode)
                with self.assertRaises(ValueError):
                    configure(alg, mode)
                for name, param in actor.planner.named_parameters():
                    head = ".4." in name or name in ("center_skip.weight", "rotation.weight", "open_span")
                    self.assertEqual(param.requires_grad, mode == "full" or mode == "heads" and head, name)
                # Positive unit gradients give identical normalized Adam steps.
                # Simulate PPO's adaptive overwrite before every mini-batch.
                with torch.no_grad():
                    for p in actor.parameters():
                        p.zero_()
                for i, lr in enumerate((5e-5, 7.5e-5, 1e-5), 1):
                    for group in alg.optimizer.param_groups:
                        group["lr"] = lr
                    for p in actor.parameters():
                        if p.requires_grad:
                            p.grad = torch.ones_like(p)
                    before = actor.bias.item()
                    prior = actor.planner.open_span.item()
                    alg.optimizer.step()
                    self.assertAlmostEqual(before - actor.bias.item(), lr, delta=1e-10)
                    delta = prior - actor.planner.open_span.item()
                    self.assertAlmostEqual(delta, 0 if mode == "frozen" else lr * 0.1, delta=1e-10)
                    self.assertEqual(stats["steps"], i)
                    self.assertEqual(stats["base_lr"], lr)
                    self.assertLess(stats["max_ratio_error"], 1e-12)

    def test_cartesian_gradients_with_transport_and_trim(self):
        torch.manual_seed(123)
        n = 8
        ctx = 0.1 * torch.randn(n, 34)
        ctx[:, :7] = 0
        ctx[2:, 0] = 1
        ctx[2:, 1:3] = 0.5
        ctx[4:, 4] = 1
        adjust = torch.zeros(n, 23)
        adjust[:, 14:18] = 0.4
        adjust[:, 20] = ctx[:, 4]
        trim = torch.zeros(n, 31)
        trim[:, 9] = torch.linspace(0., 1., n)
        kin = torch.zeros(n, 145)
        kin[:, 42:60] = torch.eye(3).flatten().repeat(2) * 0.1
        obs = dict(context=ctx, kinematics=kin, armor_profile=torch.zeros(n, 6),
                   grasp_adjust=adjust, armor_trim=trim)
        actor = CartesianModel(
            obs, {"actor": ["context"]}, "actor", 14, hidden_dims=[8],
            planner_type="factorized",
            distribution_cfg=dict(class_name="rsl_rl.modules.distribution:GaussianDistribution",
                                  init_std=0.008, std_type="log"),
        )
        alg = algorithm(actor)
        before = actor(obs).detach()
        stats = configure(alg, "full")
        actor(obs, stochastic_output=True)
        torch.testing.assert_close(before, actor.output_mean)
        actor.output_mean.square().sum().backward()
        for name, p in actor.planner.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)
            if name.split(".")[0] in ("approach", "drive", "pivot"):
                self.assertEqual(p.grad.count_nonzero().item(), 0, name)
        self.assertGreater(actor.planner.center[0].weight.grad.abs().sum().item(), 0)
        alg.optimizer.step()
        self.assertEqual(stats["steps"], 1)


if __name__ == "__main__":
    unittest.main()
