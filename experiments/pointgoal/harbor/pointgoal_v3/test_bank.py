"""CPU tests for the v3.0 branch boundary. No simulator or GPU required."""

import unittest
from types import SimpleNamespace

import torch

from harbor.pointgoal_v3.bank import Bank, Snapshot, _DATA, _ENV, _FEEDBACK, _SKIN


def fixture(n, offset=0):
    # Every row and field differs. Some buffers rebind between observations,
    # others must keep a fixed address in a replayed graph.
    count = 0

    def make(width=1, dtype=torch.float32):
        nonlocal count
        count += 1
        t = torch.arange(n * width).reshape(n, width) + offset + 100 * count
        return t.to(dtype)

    def fields(names):
        return SimpleNamespace(**{k: make() for k in names})

    env = fields(_ENV)
    env.num_envs = n
    env.ids = torch.arange(n)
    env.episode_length_buf = make(dtype=torch.long).flatten()
    env.reached = env.ids % 2 == 0
    env.rng = torch.Generator().manual_seed(42)
    env.feedback = fields(_FEEDBACK)
    env.feedback.armor_profile = torch.tensor([[1., 2.]]).expand(n, 2)
    p = env.p = fields("q v ctrl targets rates history_t".split())
    p.fields = dict(body_mass=make(3), geom_size=make(6).reshape(n, 2, 3))
    p.d = fields(_DATA)
    p.d.qacc_warmstart = make(3)
    p.d.act = torch.empty(n, 0)
    p.skin = fields(_SKIN)
    p.skin.ticks = make(dtype=torch.int32).flatten()
    p.skin.prox = p.skin.good = torch.empty(n, 0)
    p.armor = fields(["tensor"])
    p.edge = fields(["tensor"])
    p.grasp = fields(["hit_t", "sides_t", "area_t"])
    p.refresh = lambda: setattr(p, "pos", p.q * 2)
    c = fields(["state", "edge", "face"])
    c.env = env
    env.cached = None
    env.draws = 0

    def get_observations():
        if env.cached is None:
            env.draws += 1
            env.feedback.ticks += 1
            env.feedback.adjust = make(2)
            env.cached = dict(armor_profile=env.feedback.armor_profile,
                              grasp_adjust=env.feedback.adjust, supported=env.ids % 2 == 1,
                              cloud=torch.rand((n, 4, 3), generator=env.rng))
        return env.cached

    env.get_observations = get_observations
    return Bank(env, c)


class TestBank(unittest.TestCase):
    def assert_snapshot_equal(self, a, b):
        self.assertEqual(a.data.keys(), b.data.keys())
        for k in a.data:
            torch.testing.assert_close(a.data[k], b.data[k], rtol=0, atol=0, msg=k)

    def test_repeat_cross_world_preserves_peers(self):
        a, b = fixture(3), fixture(7, 1000)
        saved = a.save(torch.tensor([2, 0]))
        peers = torch.tensor([0, 1, 4, 6])
        untouched = b.save(peers)
        rng = b.env.rng.get_state()
        ids, rows = torch.tensor([3, 2, 5]), torch.tensor([1, 0, 1])
        addr = b.env.p.q.data_ptr()
        obs = b.restore(saved, ids, rows)
        self.assertIs(obs, b.env.get_observations())
        self.assertIs(obs["grasp_adjust"], b.env.feedback.adjust)
        self.assertEqual(b.env.draws, 1)
        self.assertEqual(b.env.p.q.data_ptr(), addr)
        self.assertTrue(torch.equal(b.env.rng.get_state(), rng))
        self.assertTrue(torch.equal(b.env.ids, torch.arange(7)))
        self.assertTrue(torch.equal(b.env.p.pos, b.env.p.q * 2))
        self.assert_snapshot_equal(b.save(ids), saved.select(rows))
        self.assert_snapshot_equal(b.save(peers), untouched)

    def test_auto_reset_and_rebinding(self):
        b = fixture(5)
        ids = torch.tensor([3, 1])
        saved = b.save(ids)
        expected = saved.select(torch.tensor([0, 1]))
        b.env.prev_error.zero_()
        b.env.max_height = torch.zeros_like(b.env.max_height)
        b.control.state = torch.zeros_like(b.control.state)
        b.env.feedback.yaw.zero_()
        b.env.episode_length_buf.zero_()
        b.env.cached = None
        b.env.get_observations()
        b.restore(saved, ids)
        self.assertEqual(b.env.draws, 2)
        self.assert_snapshot_equal(b.save(ids), expected)
        b.env.p.d.qacc_warmstart.zero_()
        b.restore(saved, ids.flip(0))
        self.assert_snapshot_equal(b.save(ids.flip(0)), expected)

    def test_composition_and_errors(self):
        b = fixture(3)
        parts = [b.save(torch.tensor([i])) for i in (2, 0)]
        joined = Snapshot.cat(parts)
        self.assertEqual(len(joined), 2)
        self.assert_snapshot_equal(joined, b.save(torch.tensor([2, 0])))
        empty = torch.empty(0, dtype=torch.long)
        self.assertIs(b.restore(b.save(empty), empty), b.env.cached)
        with self.assertRaises(ValueError):
            b.save(torch.tensor([False, True, True]))
        with self.assertRaises(ValueError):
            b.restore(joined, torch.tensor([0]))
        broken = Snapshot({**joined.data, "control.edge": torch.zeros(2, 3)})
        before = b.save(b.env.ids)
        with self.assertRaisesRegex(ValueError, "control.edge"):
            b.restore(broken, torch.tensor([0, 1]))
        self.assert_snapshot_equal(b.save(b.env.ids), before)


if __name__ == "__main__":
    unittest.main()
