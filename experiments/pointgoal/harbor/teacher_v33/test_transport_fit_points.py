"""Prevent private features, mixed training pools and favorable-but-immobile fits."""
import unittest

import numpy as np
import torch

from . import transport_fit_points as fit


class MotionGate(unittest.TestCase):
    def test_vote(self):
        self.assertTrue(fit.gate.eligible(20,19,19,20))
        self.assertFalse(fit.gate.eligible(20,18,19,20))
        self.assertFalse(fit.gate.eligible(20,19,18,20))
        self.assertFalse(fit.gate.eligible(14,14,14,14))
        self.assertFalse(fit.gate.eligible(20,20,0,0))

    def test_displacement_required(self):
        q = np.zeros((260,7))
        q[:,3] = 1.
        box = np.zeros((260,3))
        box[-1,0] = .6
        wheels = np.ones((260,2))
        wheels[75:220] = 0.
        target = np.array([1.,0.,.1])
        row = fit.gate.measure(wheels,box,q,target)
        self.assertEqual((row["first"],row["stop"],row["rows"]),(145,75,40))
        self.assertFalse(row["half"])
        wheels[110,1] = .4
        self.assertEqual(fit.gate.measure(wheels,box,q,target)["first"],35)
        wheels[110,1] = 0.
        q[-1,0] = .5
        self.assertTrue(fit.gate.measure(wheels,box,q,target)["half"])
        box[-1,0] = .35
        self.assertFalse(fit.gate.measure(wheels,box,q,target)["half"])

    def test_shapes_and_symmetry(self):
        centers = torch.tensor([[[0.,-.6,.3],[.4,-.8,.5]]])
        axes = torch.eye(3).repeat(1,2,1,1)
        x = fit.projections(centers,axes)
        axes[:,1,:,:2] *= -1
        reversed_goal = fit.projections(centers,axes)
        torch.testing.assert_close(x,reversed_goal,atol=2e-6,rtol=1e-5)
        self.assertEqual(x.shape,(1,fit.DIM))
        self.assertEqual(fit.Policy()(x).shape,(1,2))
        with self.assertRaises(ValueError):
            fit.inputs(torch.zeros(2,1,128,6))

    def test_independent_controls(self):
        a = torch.tensor([[1.],[2.]])
        part = lambda x:dict(x=x,y=x.clone(),extra=torch.tensor([True,False]))
        data = dict(old=part(a),new=part(a+10))
        x,y = fit.rows(data,"new","anchors")
        self.assertEqual(x.tolist(),[[2.]])
        self.assertEqual(y.tolist(),[[2.]])
        self.assertTrue(torch.equal(fit.rows(data,"old","combined")[0],a+10))
        self.assertFalse(fit.passes([.2,.2],[.2,.5],[.2,.4]))
        self.assertFalse(fit.passes([.1,.1],[.2,.5],[.1,.1]))
        self.assertTrue(fit.passes([.1,.3],[.2,.5],[.2,.4]))


if __name__=="__main__":
    unittest.main()
