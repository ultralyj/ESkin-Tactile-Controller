import unittest
from unittest.mock import patch

import torch
from torch import nn

from . import test_point_phase as mock_grasp, transport_trial_points as tr


class Wheels(nn.Module):
    def forward(self,obs):
        return obs.new_tensor([[.8,-.9]]).expand(len(obs),2)


def actor(park=False):
    base = mock_grasp.model("conditioned")
    data = dict(average=base.average,grasp=base.grasp,prepare=base.prepare)
    return tr.Transfer(None if park else Wheels(),base.baseline,data,"conditioned",2,base.home,base.limits,base.rates)


class Gate(unittest.TestCase):
    def setUp(self):
        self.obs = {k:torch.zeros((2,*size)) for k,size in tr.p6.bc.INPUTS.items()}
        self.obs["cloud"][:,0,:,1] = -.7
        self.obs["cloud"][1,1,:,2] = -.25
        self.x = mock_grasp.measurements()[[0,0]]

    def tick(self,model):
        with patch.object(tr.p6.pm,"measure",return_value=self.x),patch.object(
                tr.fit,"inputs",return_value=torch.zeros(2,tr.fit.DIM)):
            a = model(self.obs)
            self.obs["proprio"][:,-14:] = a
            return a

    def test_wait_for_grasp_then_hold_and_move(self):
        m = actor()
        m.t = 70
        self.tick(m)
        for i in range(145):
            a = self.tick(m)
            self.assertFalse(a[:,12:].any())
        self.assertEqual(m.enabled.tolist(),[True,False])
        self.assertLess(float(a[0,0]),0.)
        self.assertGreater(float(a[1,0]),0.)
        step = self.tick(m)
        torch.testing.assert_close(step[:,:12],a[:,:12])
        torch.testing.assert_close(step[:,12:],torch.tensor([[.04,-.05],[0.,0.]]))
        self.assertEqual(m.running.tolist(),[True,False])
        self.obs["cloud"][0,0,5,2] = -.25
        current = self.tick(m)
        self.assertFalse(current[:,12:].any())
        self.obs["cloud"][:,:,:,2] = .1
        self.assertFalse(self.tick(m)[:,12:].any())

    def test_permanent_stop_without_height(self):
        m = actor()
        m.t = 70
        self.tick(m)
        self.tick(m)
        m.t = 71+tr.fit.gate.AGE
        self.obs["cloud"][:,0,:,2] = -.25
        self.assertFalse(self.tick(m)[:,12:].any())
        self.obs["cloud"][:,0,:,2] = .1
        self.assertFalse(self.tick(m)[:,12:].any())

    def test_never_roll_park_control(self):
        m = actor(True)
        m.t = 70
        self.tick(m)
        self.tick(m)
        m.t = 71+tr.fit.gate.AGE
        self.assertFalse(self.tick(m)[:,12:].any())
        with self.assertRaises(ValueError):
            m(dict(**self.obs,success=False))

    def test_brake_uses_last_applied(self):
        prior = torch.tensor([[-.5,.7],[.4,-.3]])
        commanded = -prior
        speed = tr.velocity(prior,commanded,torch.tensor([True,False]),torch.tensor(tr.LIMITS))
        torch.testing.assert_close(speed,torch.tensor([[-.46,.65],[.36,-.25]]))


if __name__=="__main__":
    unittest.main()
