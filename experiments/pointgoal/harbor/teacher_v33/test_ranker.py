"""CPU-only gates. No fitting or simulation performed here."""
from pathlib import Path
import tempfile
import unittest

import torch

from . import hold_data, rank_check, ranker
from .evidence import save
from .motion_gate import robust


class RankTests(unittest.TestCase):
    def test_stress(self):
        row = dict(n=8, gain=6, loss=0, added=0, sham=0)
        self.assertTrue(robust(row, False))
        self.assertFalse(robust(row, True))
        self.assertTrue(robust(dict(row, gain=8), True))
        for bad in ("loss", "added", "sham"):
            self.assertFalse(robust({**row, "gain": 8, bad: 1}, False))

    def test_features(self):
        obs = dict(context=torch.zeros(3, 34), geometry=torch.zeros(3, 66),
                   teacher=torch.zeros(3, 21))
        history = torch.zeros(3, 20, 16)
        obs["context"][:, 28:32] = torch.tensor([.3, .7, 1., -.8])
        obs["teacher"][:, 17:19] = torch.tensor([3., 4.])
        history[:, -1, 6] = .04
        x = hold_data.features(obs, history)
        self.assertEqual(x.shape, (3, len(hold_data.FEATURE_NAMES)))
        self.assertAlmostEqual(float(x[0, 3]), 1.5)
        self.assertAlmostEqual(float(x[1, 17]), 3.)
        self.assertAlmostEqual(float(x[2, -1]), .04)
        obs.update(source=torch.rand(3), future=torch.rand(3), dropped=torch.ones(3))
        self.assertTrue(torch.equal(x, hold_data.features(obs, history)))

    def test_multiple_positives(self):
        a = [dict(repeated=True, repeats=[dict(hit=False, added=[], lost=False) for _ in range(2)])
             for _ in range(6)]
        row = dict(actions=a, stage="loaded")
        a[3]["repeats"][1]["added"] = ["wrist"]
        y = hold_data.outcomes(row, [2, 5])
        self.assertEqual(y, [0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0])
        with self.assertRaises(ValueError):
            hold_data.outcomes(row, [3])
        with self.assertRaises(ValueError):
            hold_data.outcomes(dict(row, stage="stable"), [5])

    def test_rejected_action_gate(self):
        with tempfile.TemporaryDirectory() as name:
            dest = Path(name)
            save(dest/"result.json", dict(passed=False))
            with self.assertRaises(ValueError):
                hold_data.permissions(dest, ".")

    def test_frozen_scope(self):
        from .motion_gate import protocol
        with tempfile.TemporaryDirectory() as name:
            dest = Path(name)
            gate = dest/"design.json"
            save(gate, dict(pool="motion01", names=list(range(6))))
            self.assertEqual(protocol(dest, ".")[0], set())
            save(gate, dict(pool="motion02", names=list(range(6))))
            with self.assertRaises(ValueError):
                protocol(dest, ".")
            save(gate, dict(pool="motion02", names=[0, 1, 2], excluded=[3, 4, 5], variant="latch"))
            self.assertEqual(protocol(dest, "."), ({3, 4, 5}, (7314007, 8314017)))

    def test_three_branch_pairing(self):
        from unittest.mock import patch
        from . import panel
        from .evidence import proposals
        states = [dict(index=0, source=413, age=19, stage="loaded")]
        rows = [dict(source=413, age=19, wrist=False, chassis=False, tipped=False,
                     dropped=False, landed=False, regrasp=False,
                     requested=i, changed=i, yaw_changed=i, wheels_changed=i, arm_changed=i,
                     success=i==2, clean_carry=i==2, loss=None, loss_bound=1000) for i in range(3)]
        mask = {3, 4, 5}
        with patch.object(panel, "WIDTH", 3):
            pairs = panel.paired(states, [rows, rows], mask)
        self.assertEqual(panel.targets(pairs, mask), [413])
        self.assertEqual(proposals(pairs[0]["actions"], mask), [2])
        self.assertEqual(hold_data.outcomes(pairs[0], [2])[:5], [0, 1, 0, 0, 0])
        self.assertEqual(panel.WIDTH, 6)

    def test_mask_and_no_confidence(self):
        x = torch.zeros((3, 11))
        x[:, 2] = 10.
        mask = torch.tensor([1, 1, 0, 1, 1], dtype=torch.bool)
        score = ranker.utility(x, mask)
        self.assertEqual(float(score[:, 2].max()), -2.)
        targets = torch.zeros(3, 11)
        cut, curve = ranker.calibrate(score, targets)
        self.assertEqual(cut, 1.1)
        self.assertTrue(all(r["good"] == 0 for r in curve))
        net = ranker.Ranker().eval()
        net.allowed.copy_(mask)
        plan = rank_check.choose(torch.zeros(3, len(hold_data.FEATURE_NAMES)), [net, net], {3})
        self.assertEqual(plan.shape, (3, len(rank_check.LABELS)))
        self.assertFalse((plan == 3).any())
        self.assertFalse(plan[:, [rank_check.LABELS.index(k) for k in ("first", "second")]].any())

    def test_calibration(self):
        score = torch.zeros(4, 5)
        score[:, 1] = torch.tensor([.95, .9, .62, .12])
        targets = torch.zeros(4, 11)
        targets[:2, 1] = 1.
        targets[2, 6] = 1.
        cut, _ = ranker.calibrate(score, targets)
        r = ranker.quality(score, targets, cut)
        self.assertEqual((r["good"], r["harm"], r["chosen"]), (2, 0, 2))

    def test_no_double_counting(self):
        rows = [dict(index=2*i+j, source=i, stage=("loaded", "late")[j], age=35+80*j)
                for i in range(12) for j in (0, 1)]
        remaining = dict(loaded=4, late=4)
        subset = rank_check.split(rows, 333, remaining)
        self.assertEqual(len({p["source"] for p in subset}), len(subset))
        self.assertEqual(len(subset), 8)
        self.assertTrue(all(p["age"] == 35 and p["index"] % 2 == 0 for p in subset))
        self.assertTrue(all(p["stratum_age"] == 115 for p in subset if p["stage"] == "late"))

    def test_physical_and_adverse_events(self):
        f = dict(clean_carry=False, success=False, wrist=False, chassis=False, tipped=False,
                 arm_changed=0, changed=0, dropped=True)
        y = dict(f, arm_changed=10, changed=10, clean_carry=True, success=True, dropped=False)
        self.assertTrue(rank_check.outcome(f, y, dict(ok=True))["gain"])
        self.assertFalse(rank_check.outcome(f, y, dict(ok=False))["gain"])
        self.assertFalse(rank_check.outcome(f, dict(y, wrist=True), dict(ok=True))["gain"])
        self.assertTrue(rank_check.outcome(y, f, None)["hit_loss"])

    def test_reproduce_same_four(self):
        def rows(start):
            out = []
            for i in range(96):
                s = ("stable", "late", "loaded")[i % 3]
                a = dict(gain=start <= i < start+4, loss=False, hit_loss=False, clean=False,
                         hit=False, changed=True, dropped=False, added=[], unconfirmed=False)
                out.append(dict(stage=s, source=i, seed=3,
                                scores={tag: dict(a) for tag in rank_check.LABELS},
                                choices={tag: 2 for tag in rank_check.LABELS}))
            return out
        self.assertTrue(rank_check.analyze([rows(0), rows(0)])["passed"])
        self.assertFalse(rank_check.analyze([rows(0), rows(1)])["passed"])
        adverse = rows(0)
        adverse[4]["scores"]["second"]["added"] = ["chassis"]
        self.assertFalse(rank_check.analyze([rows(0), adverse])["passed"])


if __name__ == "__main__":
    unittest.main()
