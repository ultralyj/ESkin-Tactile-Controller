"""CPU contracts for residual sampling, timeouts, masking and checkpoint reload."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from tacdex.carry_residual import ResidualPolicy, advantages, train


class ToyCarry:
    def __init__(self):
        self.seeds = []

    def reset(self, seed):
        self.seeds.append(seed)
        self.ticks = 0
        self.load = np.float32(2 * (seed % 2) - 1)
        return self.observation()

    def observation(self):
        return dict(visual=np.array([self.ticks / 4]), skin=np.array([self.load]))

    def step(self, residual):
        assert residual.shape == (12,) and np.max(np.abs(residual)) <= 1
        self.ticks += 1
        return self.observation(), self.load * residual[0], False, self.ticks == 4, {}


class ResidualTest(unittest.TestCase):
    def test_timeout_boundary(self):
        result = advantages(torch.tensor([1., 2., 3.]), torch.zeros(3), torch.ones(3),
                            torch.tensor([False, False, True]),
                            torch.tensor([False, True, True]), gamma=1, lam=1)
        torch.testing.assert_close(result, torch.tensor([5., 3., 3.]))

    def test_mask_and_zero_initial_action(self):
        obs = dict(visual=[1], skin=[1])
        policy = ResidualPolicy(1, 1)
        np.testing.assert_array_equal(policy.act(obs), np.zeros(12))
        with torch.no_grad():
            policy.mean.weight.fill_(.2)
        masked = policy.act(obs, mask_skin=True)
        np.testing.assert_array_equal(masked, policy.act(dict(visual=[1], skin=[0])))
        self.assertTrue(np.any(policy.act(obs) != masked))
        policy.mask_skin = True
        np.testing.assert_array_equal(masked, policy.act(dict(visual=[1], skin=[123])))

    def test_train_reload_resume(self):
        env = ToyCarry()
        with TemporaryDirectory() as temp:
            root = Path(temp)
            base = root / "base"
            base.write_bytes(b"test base")
            args = dict(seed=7, updates=2, rollout_steps=8, minibatch=8, epochs=1)
            trained = train(env, base, root / "initial", **args)
            path = root / "initial/residual.pt"
            loaded = ResidualPolicy.load(path, checkpoint=base)
            obs = env.observation()
            np.testing.assert_array_equal(trained.act(obs), loaded.act(obs))
            self.assertTrue(np.any(loaded.act(obs)))
            resume_env = ToyCarry()
            train(resume_env, base, root / "resume", resume=path, **args)
            self.assertGreater(resume_env.seeds[0], max(env.seeds))
            base.write_bytes(b"different base")
            with self.assertRaisesRegex(ValueError, "base deployment"):
                ResidualPolicy.load(path, checkpoint=base)


if __name__ == "__main__":
    unittest.main()
