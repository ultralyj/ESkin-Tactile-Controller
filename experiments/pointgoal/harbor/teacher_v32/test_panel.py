"""3.2.1. CPU-only pairing, replay and history checks."""
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from . import panel


def row(source=9, age=12, ok=False, **kwargs):
    values = dict.fromkeys(panel.EVENTS, False)
    values.update(source=source, age=age, success=ok, clean_carry=ok, requested=int(ok),
                  changed=int(ok), wheels_changed=int(ok), yaw_changed=int(ok),
                  loss=100, loss_bound=100)
    values.update(kwargs)
    return values


class TestPanel(unittest.TestCase):
    def test_paired_labels_and_unique_scene(self):
        states = [dict(index=i, source=9, age=a, stage=g)
                  for i, (a, g) in enumerate([(12, "loaded"), (56, "late")])]
        repeats = [[row(age=a, ok=j in (1, 2, 3)) for a in (12, 56) for j in range(6)]
                   for _ in range(2)]
        repeats[0][1]["changed"] = 0
        repeats[1][3]["clean_carry"] = False
        blocked = set()
        pairs = panel.paired(states, repeats, blocked)
        self.assertEqual(panel.targets(pairs, blocked), [9])
        self.assertEqual(pairs[0]["positives"], [2])
        self.assertEqual(pairs[1]["positives"], [1, 2, 3])
        repeats[1][8].update(clean_carry=False, tipped=True)
        pairs = panel.paired(states, repeats, blocked)
        self.assertEqual(blocked, {2})
        panel.targets(pairs, blocked)
        self.assertEqual(pairs[0]["label"], 0)
        self.assertEqual(pairs[1]["label"], 1)
        repeats[1][10]["source"] = 5
        with self.assertRaises(ValueError):
            panel.paired(states, repeats, blocked)

    def test_stable_and_existing_hits_keep_f(self):
        for stable in (True, False):
            states = [dict(index=0, source=9, age=12, stage="stable" if stable else "loaded")]
            trial = [row(success=not stable)] + [row(ok=True) for _ in range(5)]
            pairs = panel.paired(states, [trial, trial], set())
            self.assertEqual(panel.targets(pairs, set()), [])
            self.assertEqual(pairs[0]["label"], 0)

    def test_wheel_change_requires_executed_yaw(self):
        audit = np.zeros((6, 1, len(panel.AUDIT_NAMES)))
        audit[1:4, 0, 23] = 1
        audit[1:4, 0, 3] = .3
        audit[2:4, 0, 7] = .1
        audit[3, 0, 10] = .1
        audit[5, 0, 14] = .05
        trace = dict(audit=audit)
        self.assertEqual(panel._audit(trace, np.array([1]), np.array([5])).tolist(), [[3, 2, 1, 1]])
        with self.assertRaises(RuntimeError):
            panel._audit(trace, np.array([1]), np.array([6]))
        audit[2, 0, 6] = .03
        with self.assertRaises(RuntimeError):
            panel._audit(trace, np.array([1]), np.array([5]))

    def test_causal_history_and_last_contact(self):
        env = SimpleNamespace(ids=torch.arange(2))
        env.p = SimpleNamespace(armor=SimpleNamespace(tensor=torch.ones(2, 9, 2)))
        ctrl = SimpleNamespace(env=env, ready_mask=torch.ones(2, dtype=torch.bool))
        collector = panel.Collector(env)
        bank = SimpleNamespace(save=lambda ids: panel.Snapshot({"p.q": ids[:, None]}))
        active = torch.ones_like(ctrl.ready_mask)
        for t in range(71):
            old = torch.full((2, 20, 16), t-1)
            ctrl.history = old+1
            if t >= 66:
                ctrl.ready_mask[0] = False
                env.p.armor.tensor[0] = 0.
            collector.capture(t, bank, ctrl, active, old)
        states, bank, previous, current = collector.finish([row(dropped=True), row(ok=True)])
        self.assertEqual([s["stage"] for s in states], ["loaded", "stable", "late"])
        self.assertEqual(states[-1]["age"], 15)
        self.assertEqual(len(bank), 3)
        self.assertEqual(previous[:, 0, 0].tolist(), [-1, -1, 14])
        self.assertEqual(current[:, 0, 0].tolist(), [0, 0, 15])


if __name__ == "__main__":
    unittest.main()
