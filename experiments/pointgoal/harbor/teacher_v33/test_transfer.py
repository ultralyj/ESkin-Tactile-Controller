"""Student input firewall and attribution of executed controls."""
import unittest

import numpy as np
import torch

from . import point_demos as demos
from .rank_ground import Direct


class TransferTests(unittest.TestCase):
    def test_full_rate_storage(self):
        from .bounded_points import audit_labels
        scores = [dict(clean_carry=True,arm_changed=2,changed=2,min_error_m=.01,first_s=.08)]
        executed = np.linspace(0.,.5,4*14,dtype=np.float32).reshape(4,1,14)
        trace = dict(done=np.array([[False],[False],[False],[True]]),delta=np.array([[0.],[0.],[.1],[.2]]),
                     applied_action_50hz=executed)
        inputs = torch.zeros((4,1,demos.WIDTH-14),dtype=torch.float16)
        inputs[1:,0,-58:-44] = torch.from_numpy(executed[:-1,0]).half()
        data,meta,rejected = demos.select_rows(scores,trace,[0],[2],inputs,[0],stride=1)
        meta[0]["turn"] = 2
        self.assertFalse(rejected)
        self.assertEqual(tuple(data.shape),(4,1641))
        self.assertEqual(audit_labels(data,meta,trace,[None]).tolist(),[False,False,True,True])
        with self.assertRaises(ValueError):
            audit_labels(data,meta,trace,[dict(first=3)])
        meta[0]["turn"] = 3
        with self.assertRaises(ValueError):
            audit_labels(data,meta,trace,[None])

    def test_command_pairing(self):
        from .point_set import audit_scene, stats
        executed = np.linspace(0., .6, 7*14, dtype=np.float32).reshape(7, 1, 14)
        delta = np.zeros((7, 1))
        delta[4] = .1
        row = dict(source=0, steps=7, count=2, changed_samples=1,
                   mode=2, first_support=1, servo_start=4)
        data = torch.zeros(2, demos.WIDTH, dtype=torch.float16)
        data[:, -14:] = torch.from_numpy(executed[::4, 0]).half()
        data[1, -72:-58] = torch.from_numpy(executed[3, 0]).half()
        flags = audit_scene(row, data, executed, delta, [7])
        self.assertEqual(flags.tolist(), [False, True])
        self.assertEqual(stats(data, flags)["servo_changed"]["rows"], 1)
        for col in (-72, -58, -1):
            shifted = data.clone()
            shifted[1, col] += .1
            if col == -58:
                self.assertEqual(stats(shifted, flags)["servo_changed"]["touch_any"], 1)
            else:
                with self.assertRaises(ValueError):
                    audit_scene(row, shifted, executed, delta, [7])

    def test_exposure_and_surface(self):
        from .touch_audit import surface_gap, stamps
        self.assertEqual(stamps(6, 10, 25), (3, 5))
        self.assertEqual(stamps(10, 10, 25), (8, 10))
        centers = np.array([[.2, 0., 0.], [-.3, .4, 0], [.25, .15, .35]])
        np.testing.assert_allclose(surface_gap(centers, np.array([.2, .2, .3])),
                                   [0., np.sqrt(.05), np.sqrt(.005)])

    def test_whitelist_roundtrip(self):
        obs = {key:torch.rand((2, *shape)) for key, shape in demos.INPUTS.items()}
        obs["teacher"] = torch.full((2, 21), float("nan"))
        data = torch.cat((demos.pack(obs), torch.rand(2, 14)), 1).half()
        self.assertEqual(tuple(data.shape), (2, 1641))
        result, actions = demos.unpack(data)
        self.assertEqual(set(result), {"cloud", "proprio", "skin"})
        self.assertTrue(torch.equal(result["cloud"], obs["cloud"].half()))
        self.assertEqual(tuple(actions.shape), (2, 14))
        with self.assertRaises(ValueError):
            demos.unpack(data[:, :-1])
        data[0, -1] = 2.
        with self.assertRaises(ValueError):
            demos.unpack(data)

    def test_strict_clean_only(self):
        scores = [dict(clean_carry=(j != 2), arm_changed=int(j == 1), changed=int(j == 1),
                       min_error_m=.01, first_s=.16) for j in range(4)]
        trace = dict(done=np.zeros((11, 4), dtype=bool), delta=np.zeros((11, 4)),
                     applied_action_50hz=np.zeros((11, 4, 14), dtype=np.float32))
        trace["done"][8, :] = True
        trace["delta"][5:9, 1] = .2
        trace["applied_action_50hz"][8, 1] = .25
        inputs = torch.zeros((3, 4, demos.WIDTH-14), dtype=torch.float16)
        result, index, skipped = demos.select_rows(scores, trace, list(range(4)), [0, 2, 0, 1],
                                                   inputs, [2, 2, 2, 2])
        self.assertEqual([p["source"] for p in index], [0, 1])
        self.assertEqual(len(skipped), 2)
        self.assertEqual(result.shape, (6, demos.WIDTH))
        self.assertAlmostEqual(float(result[-1, -1]), .25)
        self.assertEqual(index[1]["changed_samples"], 1)
        trace["done"][:, 1] = False
        with self.assertRaises(ValueError):
            demos.select_rows(scores, trace, list(range(4)), [0, 2, 0, 1], inputs, [2, 2, 2, 2])


if __name__ == "__main__":
    unittest.main()
