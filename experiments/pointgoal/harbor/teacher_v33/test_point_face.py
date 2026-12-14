from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from . import point_face as face
from .test_face_measure import sample


class Body(nn.Module):
    def forward(self, obs):
        return torch.full((len(obs["cloud"]),14), .4)


class Head(nn.Module):
    def forward(self, x):
        return torch.full((len(x),2), -.3)


class TestSteering(unittest.TestCase):
    def test_masked_feature_controls(self):
        x = torch.randn(4,20)
        y = face.observation(x,"center")
        self.assertEqual(y.shape,x.shape)
        self.assertTrue(torch.equal(x[:,:9],y[:,:9]))
        self.assertEqual(y[:,9:].abs().max().item(),0.)
        self.assertTrue(torch.equal(face.observation(x,"face"),x))
        with self.assertRaises(ValueError):
            face.observation(x,"planner")

    def test_revert_only_after_three_high_frames(self):
        p = face.Steering(Body(),Head(),"face",5,"cpu")
        cloud = sample()[0]
        obs = {"cloud":cloud.clone(),"proprio":torch.zeros(5,47),"skin":torch.zeros(5,44)}
        for t, high in enumerate([True,False,True,True,True,False]):
            obs["cloud"] = cloud.clone()
            if high:
                obs["cloud"][1:,0,:,2] += .08
            out = p(obs)
            torch.testing.assert_close(out[:,:12],torch.full((5,12),.4))
            torch.testing.assert_close(out[0,12:],torch.full((2,),-.3))
            torch.testing.assert_close(out[1:,12:],torch.full((4,2),.4 if t>=4 else -.3))
        self.assertEqual(p.first.tolist(),[-1,4,4,4,4])
        obs["phase"] = torch.ones(5)
        with self.assertRaises(ValueError):
            p(obs)

    def test_alignment_excludes_new_risk(self):
        a = {"aligned":np.array([4,-1,-1])}
        b = {"aligned":np.array([-1,7,4])}
        new = {"new_events":{"dropped":[]}}
        result = face.aligned(a,b,new)
        self.assertEqual(result,dict(gain=[1,2],loss=[0],passed=True))
        new["new_events"]["dropped"].append(1)
        self.assertFalse(face.aligned(a,b,new)["passed"])

    def test_cpu_fit_shapes_equivalence(self):
        # Artificial inputs with no planar features. Identical seed and sampler must agree.
        parts=[]
        for size in (30,32,40,50):
            x = torch.randn(size,22)
            x[:,9:20] = 0.
            x[:,-2:] = x[:,-2:].tanh()
            parts.append(x)
        values = []
        for recipe in face.RECIPES:
            torch.manual_seed(11)
            head = face.network()
            run = SimpleNamespace(check=lambda:None, state={})
            with patch.object(face,"STEPS",4):
                stats = face.fit(head,parts,5,recipe,run,8)
            self.assertEqual(stats["batches"],4)
            self.assertEqual(run.state,dict(supervised_updates=12,student_updates=12))
            values.append(head.state_dict())
        for key in values[0]:
            torch.testing.assert_close(values[0][key],values[1][key],rtol=0,atol=0)
