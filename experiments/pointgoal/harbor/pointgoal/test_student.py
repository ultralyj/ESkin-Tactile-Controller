"""Point-goal Student v1.0 CPU interface tests. Run from the project root."""

import unittest
from types import SimpleNamespace

import torch
from tensordict import TensorDict

from harbor.pointgoal.demos import collect, imitate, mock_dataset
from harbor.pointgoal.student import HORIZON, INPUTS, new_student


class MockWorlds:
    device = "cpu"
    num_envs = 6
    num_actions = 14
    auto_reset = False
    role = "teacher"

    def __init__(self):
        n = self.num_envs
        self.ids = torch.arange(n)
        self.ready = torch.zeros(12)
        self.p = SimpleNamespace(limits=torch.tensor([[-2., 2.]] * 12), box=0,
                                 pos=torch.zeros(n, 1, 3), q=torch.zeros(n, 12),
                                 history_t=torch.zeros(n, dtype=torch.long))
        self.obs = TensorDict({k: torch.zeros(n, *shape) for k, shape in INPUTS.items()}, [n])
        self.stationary = False

    def get_observations(self):
        return self.obs.clone()

    def reset(self, ids, cases):
        self.p.pos.zero_()
        self.goal = torch.tensor([[1., 0., 0.]] * self.num_envs)
        self.tipped = torch.zeros_like(ids, dtype=torch.bool)
        self.time = 0

    def _error(self, ids):
        return torch.ones(len(ids)), None

    def step(self, action):
        self.time += 1
        self.obs["skin"].fill_(self.time)
        if not self.stationary:
            self.p.pos[:, 0, 0] = torch.tensor([1., 0.3, -0.3, 0., 0., 0.])
        reached = self.ids == (0 if self.time == 1 else 4)
        if self.stationary:
            reached.zero_()
        error = torch.where(reached, 0.01, 0.6)
        return self.obs, None, reached | (self.ids == 4), dict(
            metrics=dict(applied_action=action * 0.5, error_m=error, success=reached))


class StudentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_supervision(self):
        env = MockWorlds()
        actor = torch.nn.Sequential()  # Replace the identity with a constant teacher.
        actor.forward = lambda obs: torch.ones(env.num_envs, 14)
        data, stats = collect(env, actor, 6, seed=4, steps=4)
        self.assertEqual((stats["successes"], stats["fallbacks"], stats["valid"]), (1, 1, 2))
        self.assertEqual(data.shape, (2, 1641))
        self.assertTrue((data[:, -14:] == 0.5).all())
        self.assertTrue((data[:, -58:-14] == 0).all())
        result = imitate(new_student(env, 42), data, 2, 42)
        self.assertLess(result["loss"], result["first_loss"])
        env.stationary = True
        data, stats = collect(env, actor, 7, seed=4, steps=4)
        self.assertIsNone(data)
        self.assertEqual((stats["attempts"], stats["simulated"]), (7, 12))

    def test_independent_bc_and_ppo(self):
        env = MockWorlds()
        alg = new_student(env, 100)
        obs = env.get_observations()
        actor = alg.get_policy()
        baseline = actor(obs).detach()
        self.assertEqual(baseline.shape, (6, 14))
        for key in INPUTS:
            shuffled = obs.clone()
            shuffled[key].normal_()
            self.assertFalse(torch.equal(baseline, actor(shuffled)))
        with self.assertRaises(ValueError):
            actor({**dict(obs), "teacher": torch.zeros(6, 21)})
        imitate(alg, mock_dataset(), batches=2, seed=100)
        self.assertFalse(torch.equal(baseline, actor(obs)))
        prev = actor(obs).detach()
        with torch.inference_mode():
            for _ in range(HORIZON):
                alg.act(obs)
                alg.process_env_step(obs, torch.randn(6), torch.zeros(6, dtype=torch.bool), {})
            alg.compute_returns(obs)
        alg.update()
        self.assertFalse(torch.equal(prev, actor(obs)))
        other = new_student(env, 99)
        other.get_policy().load_state_dict(actor.state_dict())
        torch.testing.assert_close(actor(obs), other.get_policy()(obs))


if __name__ == "__main__":
    unittest.main()
