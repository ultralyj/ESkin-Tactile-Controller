"""v2.2.3 CPU checks for the physical trigger and both learned drive paths."""
import copy
import unittest

import torch

from .loaded_model import LoadedTeacher, select_base, supported


class LoadedTests(unittest.TestCase):
    def test_contact_is_not_load(self):
        force = torch.zeros(8, 9, 2)
        force[:, :2] = .01
        age = torch.ones(8)
        age[0] = 0  # stale impulses after an asynchronous reset
        force[1, 0, 1] = 0
        force[2, 1, 0] = 2e-5
        force[3, 1, 1] = -.01
        height = torch.full((8,), .08)
        height[4] = .05
        force[5, 2:] = 0
        force[6, 2:4] = force[6, :2].clone()
        force[6, :2] = 0
        force[7, 1] = 0
        self.assertEqual(supported(force, height, age).flatten().tolist(),
                         [False]*5 + [True, True, False])

    def test_exploration_keeps_stored_action(self):
        action = torch.randn(3, 14)
        stored = action.clone()
        feedback = torch.zeros(3, 2)
        sent = select_base(action, feedback, torch.tensor([[False], [True], [False]]))
        torch.testing.assert_close(action, stored)
        torch.testing.assert_close(sent[:, :12], action[:, :12])
        torch.testing.assert_close(sent[1], action[1])
        self.assertEqual(sent[[0, 2], 12:].count_nonzero(), 0)

    def test_real_controller_and_gradients(self):
        torch.manual_seed(123)
        n = 6
        ctx = torch.zeros(n, 34)
        ctx[1:, 0] = 1
        ctx[2:, 4] = 1
        ctx[:, 32:34] = 1
        adj = torch.zeros(n, 23)
        adj[:, 14:18] = 1
        adj[:, 12] = .3
        adj[:, 20] = ctx[:, 4]
        adj[:, 8:10] = .35
        adj[:, 21:23] = .25
        obs = dict(context=ctx, kinematics=torch.zeros(n, 145),
                   armor_profile=torch.zeros(n, 6), grasp_adjust=adj,
                   armor_trim=torch.zeros(n, 31), physical=torch.zeros(n, 70),
                   teacher=torch.zeros(n, 21), supported=torch.zeros(n, 1, dtype=torch.bool))
        actor = LoadedTeacher(obs, {"actor": ["context"]}, "actor", 14, hidden_dims=[8],
                              variant="C", phase_group="D", planner_type="factorized",
                              distribution_cfg=dict(class_name="rsl_rl.modules.distribution:GaussianDistribution",
                                                    init_std=.008, std_type="log"))
        actor.reference = copy.deepcopy(actor.planner).requires_grad_(False)
        actor.planner.requires_grad_(True)
        actor.mode = "B"
        with torch.no_grad():
            actor.scale[12:] = 0
            actor.planner.drive[-1].bias.add_(.04)
            actor.drive.bias.fill_(.5)
        actor.condition = "F"
        base = actor(obs).detach()
        actor.condition = "G"
        obs["supported"][3:5] = True
        y = actor(obs)
        closed = ~obs["supported"].flatten()
        torch.testing.assert_close(y[closed], base[closed], rtol=0, atol=0)
        torch.testing.assert_close(y[:, :12], base[:, :12], rtol=0, atol=0)
        self.assertTrue((y[~closed, 12:] != base[~closed, 12:]).all())
        for mask, active in ((closed, False), (~closed, True)):
            actor.zero_grad(set_to_none=True)
            actor(obs)[mask, 12:].sum().backward()
            for head in (actor.drive, actor.planner.drive[-1]):
                self.assertEqual(bool(head.bias.grad.abs().sum()), active)
        obs["supported"].zero_()
        torch.testing.assert_close(actor(obs), base, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
