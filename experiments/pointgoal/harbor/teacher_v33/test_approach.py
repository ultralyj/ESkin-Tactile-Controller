"""CPU checks of R3 gating, scope, and restore. No simulation or fit."""
from pathlib import Path
import tempfile
import unittest

import torch

from harbor.pointgoal.core import sha
from . import approach, ranker
from .learn import save
from .turn import NAMES


def samples():
    x = torch.zeros(8, len(NAMES))
    x[:, approach.COLUMNS] = torch.tensor([
        [.65, .35, -.8, -.9, -.85],  # turn against the target
        [.65, .35, .8, .9, .8],     # moving toward it
        [.65, 1.2, .8, .9, .8],     # large heading
        [.15, 1.2, -.7, -.8, -.7],  # nearly aligned final tangent
        [.80, 1.2, .4, -.9, -.7],   # near rest
        [.45, .90, -.5, 0., 0.],
        [.45, .89, .5, 0., 0.],
        [.65, .35, .8, -.9, -.85],
    ])
    return x


class ApproachTests(unittest.TestCase):
    def test_paired_batches(self):
        from .turn_check import blocks, LABELS
        pools = {"cases00":list(range(91)), "cases01":list(range(91, 96))}
        batches = list(blocks(pools))
        self.assertEqual([k for _, _, group in batches for k in group], list(range(96)))
        self.assertTrue(all(len(group)*len(LABELS) <= 512 for _, _, group in batches))
        self.assertEqual(LABELS, ("F", "Frepeat", "fixed2", "first", "second", "region"))

    def test_region(self):
        x = samples()
        z, yes = approach.design(x)
        self.assertEqual(yes.tolist(), [True, False, True, False, False, True, False, True])
        self.assertTrue(torch.equal(z[0], z[7]))
        other = torch.randn_like(x)
        other[:, approach.COLUMNS] = x[:, approach.COLUMNS]
        self.assertTrue(torch.equal(z, approach.design(other)[0]))
        self.assertEqual(approach.coverage(x, torch.zeros(len(x), 11))["chosen"], 4)

    def test_only_pivot_and_confidence(self):
        net = approach.Approach()
        x = samples()
        with torch.no_grad():
            net.head.weight.zero_()
            net.head.bias.copy_(torch.tensor([8., -8., -8.]))
        self.assertFalse(net.select(x).any())
        net.cut.fill_(.2)
        self.assertEqual(net.select(x).tolist(), [2, 0, 2, 0, 0, 2, 0, 2])
        self.assertTrue((net.rank(x)[:, [0, 2, 3, 4]] == -2).all())
        with self.assertRaises(ValueError):
            approach.fit_fold(x, x, torch.ones(5).bool(), 123, None)

    def test_checkpoint_identity(self):
        net = approach.Approach()
        obj = dict(version="3.3.2-R2", features=NAMES, model=net.state_dict(), seed=123,
                   hold_sha=sha(Path(__file__).with_name("hold.py")),
                   feature_sha=sha(Path(__file__).with_name("turn.py")), recipe="approach",
                   recipe_sha=sha(Path(__file__).with_name("approach.py")))
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)/"temp.pt"
            save(path, obj)
            restored, seed = ranker.restore(path, "cpu", obj["version"])
            self.assertEqual(seed, 123)
            self.assertTrue(torch.equal(net.rank(samples()), restored.rank(samples())))
            for k in ("recipe_sha", "feature_sha", "recipe", "version"):
                save(path, dict(obj, **{k: "bad"}))
                with self.assertRaises(ValueError):
                    ranker.restore(path, "cpu", obj["version"])
            obj["model"]["allowed"][3] = True
            save(path, obj)
            with self.assertRaises(ValueError):
                ranker.restore(path, "cpu", obj["version"])


if __name__ == "__main__":
    unittest.main()
