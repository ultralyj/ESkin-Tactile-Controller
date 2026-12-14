"""v3.0 CPU checks for teacher inputs, replay phases and screening."""
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from .curriculum import entry_points
from .panel import StageControl
from .train import eligible, arms_for


class Training(unittest.TestCase):
    def test_stage_selection(self):
        self.assertEqual(arms_for([]), "")
        self.assertEqual(arms_for(["loaded"]), "ABD")
        self.assertEqual(arms_for(["pre"]), "GCDS")
        self.assertEqual(arms_for(["pre", "loaded"]), "ABCD")

    def test_gate_and_scaling(self):
        age = torch.tensor([0, 3, 3])
        force = torch.zeros(3, 9, 2)
        force[:, :2, 0] = torch.tensor([1.2, 2.])
        p = SimpleNamespace(q=torch.zeros(3, 14), armor=SimpleNamespace(tensor=force),
                            fields={"body_mass":torch.ones(3, 1)}, box=0,
                            host=SimpleNamespace(opt=SimpleNamespace(gravity=[0, 0, -9.81])))
        env = SimpleNamespace(p=p, num_envs=3, episode_length_buf=age,
                              feedback=SimpleNamespace(ticks=torch.tensor([0,21,90])))
        obs = dict(teacher=torch.ones(3, 21), physical=torch.ones(3, 70),
                   supported=torch.tensor([[False], [False], [True]]),
                   context=torch.zeros(3, 34))
        obs["context"][1:, 0] = 1
        for stages, target in ((["pre"], [0, 1, 0]), (["loaded"], [0, 0, 1]),
                               (["pre", "loaded"], [0, 1, 1])):
            c = StageControl(env, lambda obs:p.q, "D", None, stages)
            c.state.fill_(.1)
            x = c.features(obs)
            self.assertEqual(c.gate.flatten().tolist(), target)
            self.assertEqual(x.shape, (3,115))
            self.assertEqual(x[0,45], 0.)
            self.assertAlmostEqual(x[1,47].item(), np.log(11), places=5)
            self.assertAlmostEqual(x[1,17].item(), np.log1p(60/9.81), places=5)
            self.assertEqual((x[:,105] > 0).tolist(), target)
        self.assertTrue((obs["teacher"] == 1).all())

    def test_training_event_times(self):
        a = np.zeros((100, 2, 9, 2))
        a[15:72, 0, :2] = 1.
        d = dict(armor_impulse_Ns=a, height_m=np.ones((100, 2)),
                 early=np.ones((100, 2), bool), dropped=np.zeros((100, 2), bool),
                 steps=np.array([100, 10]))
        d["dropped"][80:, 0] = True
        self.assertEqual(entry_points(d), [[(0, 0), (1, 0)], [(0, 16)], [(0, 47)]])

    def test_promotion(self):
        base = dict(hit=7, clean=[64,79], wrist=20, chassis=9, tipped=0)
        candidate = dict(base, clean=[4,7,10,13,16])
        self.assertTrue(eligible(base, candidate)["passed"])
        for changes in (dict(wrist=21), dict(tipped=1), dict(chassis=10),
                        dict(hit=6), dict(clean=[4,7,10,13])):
            self.assertFalse(eligible(base, dict(candidate, **changes))["passed"])


if __name__ == "__main__":
    unittest.main()
