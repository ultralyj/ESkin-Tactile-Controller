"""CPU contracts for the post-grasp point controller."""
import unittest

import numpy as np
import torch

from . import grasp_width as width


class Width(unittest.TestCase):
    def test_both_clouds(self):
        x = torch.zeros(4,2,128,6)
        x[0,1,7,2] = -.201
        x[1,0,21,2] = -.201
        x[2,:,:,2] = -.199
        self.assertEqual(width.engage(x).tolist(),[False,False,True,True])
        with self.assertRaises(ValueError):
            width.engage(x[:,:1])

    def test_bounded_local(self):
        x = torch.tensor([[.4,0.,0.,0.,.4,.60,.4]])
        old = x.clone()
        beta = torch.zeros(21,12)
        beta[1,:] = 1.
        self.assertTrue((width.difference(x,beta,.004)==-.03).all())
        self.assertTrue((width.difference(x,beta,0.)==0).all())
        self.assertTrue(torch.equal(x,old))
        with self.assertRaises(ValueError):
            width.difference(x,beta,-.008)

    def test_rate_then_hold(self):
        home = torch.zeros(12)
        limits = torch.tensor([[-1.,1.]]*12)
        start = torch.zeros(2,12)
        delta = torch.full_like(start,.025)
        active = torch.tensor([True,False])
        prev = start.clone()
        rates = torch.full_like(home,.025)
        for i in range(60):
            action = width.command(i,prev,start,delta,active,home,limits,rates)
            self.assertLessEqual(float((action-prev).abs().max()),.000501)
            self.assertEqual(float(action[1].abs().max()),0.)
            self.assertAlmostEqual(float(action[0,0]),min(i+1,50)*.0005,places=6)
            prev = action
        self.assertAlmostEqual(float(prev.max()),.025,places=6)

    def test_motion_and_drift(self):
        a = np.zeros((10,2,3))
        a[:,0,0] = .4
        b = a.copy()
        b[:,0,0] -= .004
        self.assertTrue(width.assess(a,b,.004)["passed"])
        self.assertFalse(width.assess(b,a,.004)["passed"])
        b[:,:,2] += .004
        self.assertFalse(width.assess(a,b,.004)["passed"])


if __name__=="__main__":
    unittest.main()
