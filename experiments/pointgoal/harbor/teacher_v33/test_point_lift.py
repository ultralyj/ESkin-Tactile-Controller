import unittest

import torch
from torch import nn

from . import point_lift as study
from . import servo_targets as t


class Lift(unittest.TestCase):
    def setUp(self):
        self.home = torch.tensor([-.1, .2]*6)
        self.limits = torch.tensor([[-1.,2.]]*12)
        self.rates = torch.ones(12)
        self.bounds = torch.tensor([[-.6]*12,[.6]*12])
        self.width = sum(study.bc.WIDTHS)

    def test_perturbed(self):
        rows = torch.zeros(3,self.width)
        rows[:,study.ARM] = .2
        rows[1,study.ARM] = 1.
        rows[:,-2:] = -.4
        old = rows.clone()
        study.correct_history(rows, torch.tensor([True,True,False]),torch.full((3,12),-.4),
                              self.home,self.limits,self.rates,self.bounds)
        torch.testing.assert_close(rows[0,study.ARM],torch.full((12,),.6))
        torch.testing.assert_close(rows[1,study.ARM],torch.ones(12))
        self.assertTrue(torch.equal(rows[2],old[2]))
        self.assertTrue(torch.equal(rows[:,-2:],old[:,-2:]))
        self.assertTrue(torch.equal(rows[:,:t.PREVIOUS],old[:,:t.PREVIOUS]))
        self.assertTrue(torch.equal(rows[:,t.PREVIOUS+12:-14],old[:,t.PREVIOUS+12:-14]))
        desired = t.radians(rows[0, study.PREV],self.home,self.limits) + rows[0,study.ARM]*.02
        torch.testing.assert_close(desired,self.home+.004)

    def test_paired(self):
        full = torch.zeros(33,self.width)
        parts = [(torch.full((13,self.width),float(i),dtype=torch.float16),torch.zeros(13,24),
                  torch.ones(13,dtype=torch.bool)) for i in range(1,5)]
        data = (full, parts, self.home,self.limits,self.rates,self.bounds)
        def run(aug):
            gen = torch.Generator().manual_seed(1)
            noise = torch.Generator().manual_seed(2)
            return [study.draw(data,gen,noise,aug) for _ in range(2)]
        for (before,z),(after,n) in zip(run(False),run(True)):
            self.assertEqual(z,0)
            self.assertGreater(n,0)
            self.assertEqual(before.shape,(256,self.width))
            self.assertEqual(torch.bincount(before[:,0].long()).tolist(),[128,32,32,32,32])
            self.assertTrue(torch.equal(before[:128],after[:128]))
            self.assertTrue(torch.equal(before[:,:t.PREVIOUS],after[:,:t.PREVIOUS]))
            self.assertTrue(torch.equal(before[:,-2:],after[:,-2:]))
            self.assertEqual(int((after[:,study.PREV]!=0).any(1).sum()),n)
            self.assertFalse(before[:,study.ARM].any())
        self.assertEqual(float(parts[2][0].min()),3.)

    def test_bounds(self):
        label = torch.ones(1,12)*.1
        audit = dict(role="train",minimum=[-.3]*12,maximum=[.08]*12)
        bounds = study.envelope(label,[audit])
        torch.testing.assert_close(bounds[0],torch.full((12,),-.305))
        torch.testing.assert_close(bounds[1],torch.full((12,),.105))
        for role in ("verification","benchmark_only"):
            with self.assertRaises(ValueError):
                study.envelope(label,[dict(audit,role=role)])

    def test_base_unchanged(self):
        class Actor(nn.Module):
            def get_latent(self,obs):
                return obs["proprio"][:,:14]
        actor = Actor()
        actor.home,actor.limits = self.home,self.limits
        actor.mlp = nn.Identity()
        obs = {k:torch.ones((2,*shape)) for k,shape in study.bc.INPUTS.items()}
        out = study.Bounded(actor,self.rates,self.bounds)(obs)
        torch.testing.assert_close(out[:,:12],torch.full((2,12),.6))
        torch.testing.assert_close(out[:,-2:],torch.ones(2,2).tanh())
        with self.assertRaises(ValueError):
            study.Bounded(actor,self.rates,self.bounds)(dict(obs,privileged=torch.zeros(2,1)))

    def test_lift_assessment(self):
        source = dict(case=0,task="Air",grasp_lifted=False,success=False,clean_carry=False,
                      dropped=False,wrist=False,chassis=False,tipped=False)
        safe = dict(source,grasp_lifted=True)
        result = study.compare([source],[safe])
        self.assertTrue(result["lift_passed"])
        self.assertFalse(result["passed"])
        for hazard in ("chassis","wrist","dropped","tipped"):
            change = study.compare([source],[dict(safe,**{hazard:True})])
            self.assertFalse(change["lift_passed"])
            self.assertEqual(change["new_events"][hazard],[0])


if __name__=="__main__":
    unittest.main()
