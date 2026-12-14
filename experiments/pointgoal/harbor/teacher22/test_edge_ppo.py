"""v2.2.5 local regression tests for asynchronous resets and masked PPO."""
import unittest
from types import SimpleNamespace

import torch

from .edge_control import OLD_DIM, Control, correct
from .edge_ppo import Learner, Schedule, advantage, digest, log_prob


class EdgePPOTest(unittest.TestCase):
    def test_on_off_reset_and_regrip(self):
        base = torch.zeros(3, 14)
        base[:, 12:] = .13
        kin = torch.zeros(3, 60)
        kin[:, 0], kin[:, 3] = -.2, .2
        kin[:, 42:60] = torch.eye(3).flatten().repeat(2)
        args = base, kin, torch.zeros(12), torch.tensor([[-1., 1.]]*12), torch.tensor([[1., -1.]]*3)
        prev = torch.zeros(3, 2)
        raw = torch.full_like(prev, 5.)
        gate = torch.tensor([[True], [False], [True]])
        cmd, prev, sat = correct(*args, prev, raw, gate)
        self.assertTrue(sat[0])
        torch.testing.assert_close(cmd[:, 12:], base[:, 12:])
        torch.testing.assert_close(cmd[1], base[1])
        torch.testing.assert_close(cmd[0, [0, 3, 6, 9]], torch.tensor([.001, .004, -.001, -.004]))
        cmd, prev, _ = correct(*args, prev, raw, ~gate)
        torch.testing.assert_close(prev[0], torch.zeros(2))
        torch.testing.assert_close(cmd[0], base[0])
        cmd, prev, _ = correct(*args, prev, raw, gate)
        torch.testing.assert_close(cmd[0, :12], cmd[2, :12])
        self.assertAlmostEqual(float(prev[0, 0]), .1, places=6)

    def test_inputs(self):
        env = SimpleNamespace(num_envs=2, p=SimpleNamespace(q=torch.zeros(2, 10)))
        obs = dict(teacher=torch.rand(2, 21), physical=torch.rand(2, 70),
                   supported=torch.tensor([[True], [False]]))
        x = []
        for mode in ("R", "E"):
            c = Control(env, lambda _: torch.zeros(2, 14), mode)
            c.edge.fill_(1.)
            c.state.fill_(.5)
            x.append(c.features(obs))
        torch.testing.assert_close(x[0][:, :OLD_DIM], x[1][:, :OLD_DIM])
        self.assertEqual(float(x[0][1, OLD_DIM-1]), 0.)
        self.assertEqual(x[0][:, OLD_DIM:].count_nonzero(), 0)
        self.assertEqual(x[1][:, OLD_DIM:].count_nonzero(), 16)

    def test_paired_schedule(self):
        def schedule():
            env = SimpleNamespace(num_envs=6, max_episode_length=12, device="cpu",
                ids=torch.arange(6), p=SimpleNamespace(q=torch.zeros(6, 1)), cfg={"randomize":False},
                reset=lambda group, cases: None, _set_goal=lambda *args: None,
                template=torch.zeros(6,128,3), rng=torch.Generator())
            return Schedule(env, 225303)
        a, b = schedule(), schedule()
        a.reset(torch.tensor([3, 5]))
        b.reset(torch.tensor([5]))
        b.reset(torch.tensor([3]))
        self.assertEqual(a.hashes, b.hashes)
        torch.testing.assert_close(a.noise, b.noise)
        torch.testing.assert_close(a.task, b.task)
        torch.testing.assert_close(a.env.template, b.env.template)

    def test_late_penalty_and_done(self):
        r = torch.tensor([[0.], [-1.], [100.]])
        done = torch.tensor([[False], [True], [False]])
        adv = advantage(r, done, torch.zeros_like(r), torch.zeros(1))
        self.assertLess(float(adv[0]), 0)
        self.assertEqual(float(adv[1]), -1.)

    def test_update_mask(self):
        learner = Learner("cpu", 225303)
        x = torch.randn(4, 12, OLD_DIM+8)
        raw = torch.randn(4, 12, 2) * .15
        lp = log_prob(raw.flatten(0,1), torch.zeros(48, 2), learner.policy.log_std).detach().view(4,12)
        opened = torch.zeros_like(lp, dtype=torch.bool)
        batch = x, raw, lp, opened, torch.zeros_like(lp), torch.randn_like(lp), opened.clone()
        initial = digest(learner.policy.parameters())
        first = learner.update(batch, torch.zeros(12))
        self.assertEqual(first["skipped"], 9)
        self.assertEqual(initial, digest(learner.policy.parameters()))
        opened[:, ::2] = True
        second = learner.update(batch, torch.zeros(12))
        self.assertGreater(second["grad"], 0.)
        self.assertNotEqual(initial, digest(learner.policy.parameters()))
        self.assertEqual(second["critic_steps"], 18)
        self.assertEqual(second["actor_steps"]+second["skipped"], 9)


if __name__ == "__main__":
    unittest.main()
