"""Matched point-controller diagnostic, using synthetic data only."""
import unittest
from copy import deepcopy

import torch

from . import point_probe as probe


class PointProbeTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            dict(source=1,seed=4,mode=0,offset=0,count=2,steps=2,changed_samples=0,servo_start=None),
            dict(source=2,seed=4,mode=2,offset=2,count=4,steps=4,changed_samples=2,servo_start=1),
        ]
        self.flags = torch.tensor([False,False,False,True,True,False])

    def test_no_split_across_scenes(self):
        a = probe.grouping(self.rows,self.flags,6)
        self.assertEqual(a.tolist(),[False,False,True,True,True,True])
        for field,value in (("source",1),("count",3),("mode",1),("offset",1),("changed_samples",3)):
            bad = deepcopy(self.rows)
            bad[1][field] = value
            with self.assertRaises(ValueError):
                probe.grouping(bad,self.flags,6)
        with self.assertRaises(ValueError):
            probe.grouping(self.rows,~self.flags,6)

    def test_scores_average_scenes_not_frames(self):
        truth = torch.zeros(6,14)
        truth[3,13] = .5
        predicted = truth.clone()
        predicted[:2] = 1.
        summary,_ = probe.errors(predicted,truth,torch.zeros_like(truth),self.rows,self.flags)
        self.assertAlmostEqual(summary["all"]["mae"],.5)
        self.assertAlmostEqual(summary["servo"]["mae"],0.)
        self.assertEqual(summary["nontrivial"]["frames"],1)
        self.assertEqual(summary["onset"]["frames"],3)
        predicted[0,0] = torch.nan
        with self.assertRaises(ValueError):
            probe.errors(predicted,truth,torch.zeros_like(truth),self.rows,self.flags)

    def test_imitation_has_no_auxiliary_inputs(self):
        x = torch.zeros((6,1641))
        x[:, :-14] = .25
        obs,y = probe.split_batch(x)
        self.assertEqual(set(obs), {"cloud","proprio","skin"})
        self.assertEqual(tuple(y.shape),(6,14))
        self.assertTrue(all((v==.25).all() for v in obs.values()))
        self.assertTrue((y==0).all())
        with self.assertRaises(RuntimeError):
            probe.split_batch(torch.zeros((6,1642)))

    def test_gain_must_retain_original_hits_and_safety(self):
        old = [dict(case=j,task="Air",success=j==0,clean_carry=False,wrist=False,
                    chassis=False,tipped=False) for j in range(2)]
        new = deepcopy(old)
        new[1].update(success=True,clean_carry=True)
        self.assertTrue(probe.compare(old,new)["passed"])
        for update in (dict(success=False),dict(chassis=True),dict(tipped=True),dict(wrist=True)):
            disputed = deepcopy(new)
            disputed[0].update(update)
            self.assertFalse(probe.compare(old,disputed)["passed"])
        with self.assertRaises(ValueError):
            probe.compare(old,new[::-1])


if __name__ == "__main__":
    unittest.main()
