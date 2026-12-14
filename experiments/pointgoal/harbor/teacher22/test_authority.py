"""v2.2.2 CPU path tests with the real teacher and planner."""
import copy
import unittest

import torch

from .authority_model import Authority22, BOUND, DRIVE_BRANCHES, route


class DriveTests(unittest.TestCase):
    def test_gradient_and_feedback(self):
        torch.manual_seed(123)
        n = 12
        ctx = .04*torch.randn(n, 34)
        ctx[:, :7] = 0
        ctx[4:, 0] = 1
        ctx[4:, 4] = 1
        ctx[:, 32] = .5
        ctx[4:8, 33] = 1
        ctx[8:, 33] = 0
        adjust = torch.zeros(n, 23)
        adjust[:, 14:18] = 1.
        adjust[:, 12] = .3
        adjust[:, 20] = ctx[:, 4]
        adjust[:, 8:10] = .35
        adjust[:, 21:23] = .25
        obs = dict(context=ctx, kinematics=torch.zeros(n, 145),
                   armor_profile=torch.zeros(n, 6), grasp_adjust=adjust,
                   armor_trim=torch.zeros(n, 31), physical=torch.zeros(n,70),
                   teacher=torch.zeros(n,21))
        actor = Authority22(obs, {"actor":["context"]}, "actor", 14, hidden_dims=[8],
                            variant="C", phase_group="D", planner_type="factorized",
                            distribution_cfg=dict(class_name="rsl_rl.modules.distribution:GaussianDistribution",
                                                  init_std=.008, std_type="log"))
        actor.reference = copy.deepcopy(actor.planner).requires_grad_(False)
        actor.planner.requires_grad_(True)
        values = {}
        for mode in "ABC":
            actor.mode = mode
            actor.zero_grad(set_to_none=True)
            y = actor(obs)
            values[mode] = y.detach()
            y[:,12:].sum().backward()
            for branch in DRIVE_BRANCHES:
                g = sum(float(p.grad.abs().sum()) for p in getattr(actor.planner, branch).parameters()
                        if p.grad is not None)
                self.assertEqual(g > 0, mode != "A", (mode,branch))
        torch.testing.assert_close(values["A"], values["B"], rtol=0, atol=0)
        torch.testing.assert_close(values["A"][:,:12], values["C"][:,:12])
        self.assertFalse(torch.equal(values["A"][:,12:],values["C"][:,12:]))
        adjust[:,8:10] = -.4
        adjust[:,21:23] = -.5
        torch.testing.assert_close(actor(obs),values["C"],rtol=0,atol=0)

    def test_bound(self):
        z = torch.zeros(2,2)
        self.assertLessEqual(float(route("B", z, z+10, z).abs().max()), BOUND+1e-6)
        torch.testing.assert_close(route("C", z+1, z, z+2), z)


if __name__ == "__main__":
    unittest.main()
