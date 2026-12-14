"""v3.3.0. CPU-only checks of supervision, held-out screening and PPO."""

from collections import Counter, deque
from pathlib import Path
import random
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

from harbor.teacher_v33 import learn


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = nn.Linear(320, 6)
        self.critic = nn.Linear(320, 1)

    def forward(self, x):
        return self.actor(x.flatten(1)), self.critic(x.flatten(1)).flatten()


class TestLearn(unittest.TestCase):
    def test_mask_confidence(self):
        logits = torch.tensor([[0., 9., 4., 0., 0., 0.], [0., 9., 0., 0., 0., 0.]])
        self.assertEqual(learn.choose(logits, [1, 0, 1, 1, 1, 1]).tolist(), [2, 0])

    def test_training_split_and_global_block(self):
        paths = [Path("batch00"), Path("batch01")]
        states = [dict(stage=s, source=i, index=j, age=300+j)
                  for j, (s, i) in enumerate([("loaded", 1), ("late", 1), ("stable", 3)])]
        def read(path):
            return {"spec.json": {"seed": 50+paths.index(path.parent) if path.parent in paths else 0},
                    "states.json": states, "pairs.json": [dict(r, positives=[1, 3]) for r in states],
                    "blocked.json": [1]}[path.name]
        with (patch.object(learn, "batches", return_value=paths),
              patch.object(learn, "read", side_effect=read),
              patch.object(learn, "load", return_value=torch.zeros(3, 20, 16))):
            _, y, _, info = learn.dataset(Path("."))
            self.assertEqual(info["n_positive"], 2)
            self.assertEqual(y.tolist(), [3, 3, 0, 3, 3, 0])

    def test_independent_gate(self):
        f = dict(clean_carry=False, changed=0, wrist=False, tipped=False, chassis=False)
        a = dict(f, clean_carry=True, changed=3)
        items = [dict(seed=1, source=i, F=f, S=a, stage="late", single=[a]*5,
                      first={"S": [0, 2]}, allowed=[True]*6) for i in range(5)]
        self.assertTrue(learn._judge(items, "S")["eligible"])
        stable = dict(items[0], source=9, stage="stable", F=a, S=f)
        self.assertFalse(learn._judge(items+[stable], "S")["eligible"])
        items[0]["S"] = dict(a, wrist=True)
        self.assertFalse(learn._judge(items, "S")["eligible"])
        items[0]["S"] = items[1]["S"] = dict(a, changed=0)
        self.assertEqual(learn._judge(items, "S")["net"], 3)

    def test_fit(self):
        torch.manual_seed(73)
        model = Net()
        y = torch.arange(40) % 2
        x = (y.float()*2.-1.)[:, None, None].expand(40, 20, 16)
        _, fit = learn._fit(model, x, y, [True]*6, lambda: None, 12)
        self.assertLess(fit["last"], fit["first"])
        self.assertEqual(fit["correct_positive"], 20)

    def test_stable_anchor_mass(self):
        y = torch.tensor([0, 0, 0, 1, 3, 0])
        stable = torch.tensor([True, False, False, False, False, False])
        w = learn._weights(y, stable)
        self.assertAlmostEqual(w[stable].sum().item(), .35)
        self.assertAlmostEqual(w[y > 0].sum().item(), .35)
        self.assertAlmostEqual(w.sum().item(), 1., places=5)
        with self.assertRaisesRegex(ValueError, "Bad stable"):
            learn._weights(y, y > 0)
        _, fit = learn._fit(Net(), torch.randn(6, 20, 16), y, [True]*6,
                            lambda: None, 3, stable=stable)
        self.assertEqual(fit["updates"], 3)
        self.assertIn("stable_interventions", fit)

    def test_reject_already_used_state(self):
        # Early load is eligible without a drive command. Used or preloaded
        # snapshots cannot become fresh intervention examples.
        s = learn.Session.__new__(learn.Session)
        s.c = SimpleNamespace(history=torch.zeros(1, 20, 16), features=lambda o: None,
                              ready_mask=torch.tensor([True]), used=torch.tensor([False]),
                              state=torch.zeros(1, 5), carry=torch.tensor([False]))
        s.obs = {}
        s.installed = torch.tensor([0])
        s._observe()
        self.assertIsNone(s.installed)
        s.installed = torch.tensor([0])
        s.c.used[0] = True
        with self.assertRaisesRegex(RuntimeError, "not eligible"):
            s._observe()
        s.c.used[0] = False
        s.c.state[0, 0] = .001
        with self.assertRaisesRegex(RuntimeError, "not eligible"):
            s._observe()

    def test_no_ppo_if_supervised_check_fails(self):
        failed = dict(status="holdout_failed", eligible=False, passed=False)
        with (patch.object(learn, "_supervised", return_value=failed),
              patch.object(learn, "write"), patch.object(learn, "_train_groups") as train):
            result = learn.run(Path("."), lambda: None, self.fail)
            self.assertFalse(result["eligible"])
            train.assert_not_called()

    def test_early_late_and_stable_holdout_has_distinct_sources(self):
        from harbor import teacher_v33
        states = [dict(source=i, age=200, stage=stage) for stage in ("loaded", "late")
                  for i in range(100)]
        states.extend(dict(source=i+100, age=180, stage="stable") for i in range(40))
        panel = SimpleNamespace(collect=lambda *args: None)
        with (patch.object(teacher_v33, "panel", panel, create=True),
              patch.object(learn, "read", return_value=states), patch.object(learn, "write")):
            groups = learn._holdout(Path("."), dict(pools=[45]), lambda: None)
            with self.assertRaisesRegex(ValueError, "overlaps"):
                learn._holdout(Path("."), dict(pools=[3390000]), lambda: None)
        rows = [r for _, group in groups for r in group]
        self.assertEqual(len(set(r["source"] for r in rows)), 96)
        self.assertEqual(Counter(r["stage"] for r in rows), Counter(learn.HOLDOUT))

    def test_discount_uses_elapsed_time(self):
        rewards = torch.tensor([[1.], [2.], [3.], [4.]])
        decide = torch.tensor([[True], [False], [False], [True]])
        done = torch.zeros_like(decide)
        values = rewards*10
        tail = torch.tensor([8.])
        got = learn.returns(rewards, decide, done, done, values, values, tail, .5, 0.)
        self.assertEqual(got[0].item(), 1+.5*2+.25*3+.125*40)
        self.assertEqual(got[-1].item(), 4+.5*8)
        # If the horizon ends within one action, there is still one bootstrap.
        got = learn.returns(rewards[:3], decide[:3], done[:3], done[:3], values[:3],
                            values[:3], tail, .5, .97)
        self.assertEqual(got[0].item(), 1+.5*2+.25*3+.125*8)

    def test_timeout_and_true_terminal_never_use_reset(self):
        rewards = torch.tensor([[1., 1.], [999., 999.]])
        done = torch.tensor([[True, True], [False, False]])
        timeout = torch.tensor([[True, False], [False, False]])
        terminal = torch.full_like(rewards, 5.)
        got = learn.returns(rewards, done, done, timeout, terminal, rewards, rewards[-1], .9)
        self.assertEqual(got[0].tolist(), [5.5, 1.])

    def test_ppo_only_decisions(self):
        torch.manual_seed(4)
        model = Net()
        opt = torch.optim.Adam(model.parameters(), lr=.001)
        x = torch.randn(8, 3, 20, 16)
        move = torch.zeros(8, 3, dtype=torch.long)
        active = move.bool()
        done = move.bool()
        reward = torch.randn(8, 3)
        with torch.no_grad():
            logits, val = model(x.flatten(0, 1))
            old = logits.log_softmax(1)[:, 0].view(8, 3)
            val = val.view(8, 3)
        data = (x, move, old, active, val, reward, done, done, val)
        before = model.actor.weight.detach().clone()
        mask = [True]*6
        result = learn._update(model, opt, data, val[-1], x[0], mask)
        self.assertEqual(result["actor_steps"], 0)
        self.assertTrue(torch.equal(before, model.actor.weight))
        active[0, 0] = active[3, 1] = True
        old[~active] = 9000.
        result = learn._update(model, opt, data, val[-1], x[0], mask)
        self.assertEqual(result["decisions"], 2)
        self.assertFalse(torch.equal(before, model.actor.weight))
        old[0, 0] += 5
        with self.assertRaisesRegex(RuntimeError, "On-policy"):
            learn._update(model, opt, data, val[-1], x[0], mask)

    def test_no_pool_leakage_into_final_quarter(self):
        p = learn.Pool.__new__(learn.Pool)
        p.rng = random.Random(1)
        p.pools = {"loaded": [0], "late": [1], "stable": [2]}
        p.order = {k: deque() for k in p.pools}
        p.sources = [123, 123, 456]
        samples = p.draw(256, 0., Counter())
        self.assertEqual(len(samples), 4)
        self.assertEqual(p.draw(256, .75, Counter()), [])

    def test_session_decision_cooldown(self):
        class Control:
            def __init__(self):
                self.history = torch.zeros(3, 20, 16)
                self.left = torch.zeros(3, dtype=torch.long)
                self.audit = torch.zeros(3, 25)
                self.audit[:, 14] = .01
                self.carry = torch.zeros(3, dtype=torch.bool)
                self.loaded = self.air = self.arm_gate = torch.ones(3, dtype=torch.bool)
                self.drive_gate = torch.zeros(3, dtype=torch.bool)

            def features(self, obs):
                self.ready_mask = self.left == 0
                self.history = torch.cat((self.history[:, 1:], obs[:, None, :]), 1)

            def act(self, obs, choices):
                self.left = torch.where(self.ready_mask, 5, self.left)-1
                return torch.zeros(3, 14)

            def after(self, act, done):
                return torch.zeros(3), None

        terminal = torch.zeros(3, dtype=torch.bool)
        def step(cmd):
            m = dict(applied_action=cmd, success=terminal)
            return torch.ones(3, 16), torch.ones(3), terminal, dict(metrics=m, time_outs=terminal)
        s = learn.Session.__new__(learn.Session)
        s.c, s.model = Control(), Net()
        s.env = SimpleNamespace(ids=torch.arange(3), p=SimpleNamespace(history_t=terminal,
                                q=torch.ones(3, 36)), step=step, dropped=terminal, tipped=terminal,
                                chassis_touched=terminal, endpoint_touched=terminal)
        s.allowed = [True]*6
        s.clock, s.pool, s.roll_rng = 0, None, torch.Generator()
        s.group, s.source = torch.zeros(3, dtype=torch.long), torch.arange(1, 4)
        s.obs = torch.zeros(3, 16)
        s.episode = SimpleNamespace(step=lambda m: terminal)
        s._observe()
        data, boot, counts, _ = s.collect(.1, lambda: None)
        self.assertEqual(counts["decisions"], 15)
        self.assertEqual(counts["arm_change_frames"], 3 * learn.H)
        self.assertEqual(counts["changed_frames"], 3 * learn.H)
        self.assertEqual(counts["wheel_change_frames"], 0)
        self.assertEqual(s.c.left.tolist(), [1]*3)
        self.assertEqual(s.collect(.1, lambda: None)[2]["decisions"], 15)
        opt = torch.optim.Adam(s.model.parameters())
        summary = learn._update(s.model, opt, data, boot, torch.empty(0), s.allowed)
        self.assertEqual(summary["decisions"], 15)


if __name__ == "__main__":
    unittest.main()
