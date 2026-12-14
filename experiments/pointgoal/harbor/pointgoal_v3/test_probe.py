"""CPU-only checks for P1 branch selection, pairing and replay."""
import unittest

import numpy as np
import torch

from harbor.pointgoal_v3 import probe


def trace(n, steps):
    zeros = np.zeros((steps, n), dtype=bool)
    data = {k: zeros.copy() for k in (
        "early", "prior_load", "gate", "dropped", "chassis_hit_50hz", "tipped", "done")}
    data.update(height_m=np.ones((steps, n))*.1, wrist_end_N=zeros.astype(float),
                delta=np.ones((steps, n)), qpos=np.zeros((steps, n, 4)),
                armor_impulse_Ns=np.zeros((steps, n, 9, 2)),
                applied_action_50hz=np.zeros((steps, n, 14)))
    return data


class TestProbe(unittest.TestCase):
    def test_gate(self):
        x = torch.zeros((4, 34))
        x[1:, 0] = 1
        x[3, 4] = 1
        supported = torch.tensor([[False], [False], [True], [False]])
        mask = probe.early_gate(dict(context=x, supported=supported))
        self.assertEqual(mask.shape, (4, 1))
        self.assertEqual(mask[:, 0].tolist(), [False, True, False, False])

    def test_score_window(self):
        a = trace(1, 20)
        a["armor_impulse_Ns"][1:18, :, :2] = 1
        a["height_m"][7:12] = .05
        a["steps"] = [15]
        result, = probe.local_metrics(a, [3])
        self.assertEqual(result["dual"], 12)
        self.assertEqual(result["support"], 4)
        self.assertEqual(result["supported_frames"], 7)
        self.assertTrue(result["lost"])

    def test_validated_restore(self):
        a = trace(1, 70)
        b = trace(probe.M, 50)
        result, = probe.check_restore([a, a], [b, b], [0], [15])
        self.assertTrue(result["ok"])
        b["wrist_end_N"][0, 0] = 5
        result, = probe.check_restore([a, a], [b, b], [0], [15])
        self.assertFalse(result["ok"])
        b["wrist_end_N"][0, 0] = 0
        b["qpos"][49, 0, 0] = .01
        result, = probe.check_restore([a, a], [b, b], [0], [15])
        self.assertFalse(result["ok"])
        b["qpos"][49, 0, 0] = 0
        b["applied_action_50hz"][0, 0, 0] = 2e-6
        result, = probe.check_restore([a, a], [b, b], [0], [15])
        self.assertFalse(result["ok"])

    def test_prefix(self):
        prefix = {"v": np.arange(probe.H*2).reshape(-1, 2)}
        suffix = {"v": np.full((probe.H-7, 3), -1)}
        result = probe.splice(prefix, suffix, [1, 1, 0], [7, 11, 9])["v"]
        self.assertEqual(result.shape, (probe.H, 3))
        self.assertEqual(result[6:8, 0].tolist(), [13, -1])
        self.assertEqual(result[10:12, 1].tolist(), [21, -1])
        self.assertEqual(result[8:10, 2].tolist(), [16, -1])

    def test_paired_candidates_and_safety(self):
        n = 2*probe.M*probe.K
        empty = dict(wrist=False, chassis=False, tipped=False, dropped=False, landed=False,
                     regrasp=False, success=False, clean_carry=False)
        simple = dict(empty, initial_gate=True, dual=0, support=0, changed=1, lost=True)
        scores = [dict(empty) for _ in range(n)]
        a, b = [[dict(simple) for _ in range(n)] for _ in range(2)]
        post = probe.K*probe.M
        a[1]["dual"] = b[2]["dual"] = 5
        a[post+3]["support"] = b[post+3]["support"] = 25
        rows = probe.compare([(a, scores), (b, scores)])
        self.assertEqual(rows[0]["repeat_wins"], [])
        self.assertEqual(rows[probe.K]["repeat_wins"], [3])
        b[1]["dual"] = 5
        scores[post+3]["wrist"] = True
        rows = probe.compare([(a, scores), (b, scores)])
        self.assertEqual(rows[0]["repeat_wins"], [1])
        self.assertEqual(rows[probe.K]["repeat_wins"], [])

    def test_cloud_alignment(self):
        size = torch.tensor([[.45, .35, .6], [.4, .4, .6]])
        cloud = probe.clouds(size, 318)
        torch.testing.assert_close(cloud, probe.clouds(size, 318))
        self.assertFalse(torch.equal(cloud[0, 0], cloud[1, 0]))


if __name__ == "__main__":
    unittest.main()
