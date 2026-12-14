import unittest
from unittest.mock import patch
import torch
from torch import nn

from . import point_phase as p


class Fixed(nn.Module):
    def forward(self,obs):
        return obs["proprio"].new_full((len(obs["proprio"]),14),.25)


def model(recipe):
    home = torch.zeros(12)
    bounds = torch.tensor([[-1.,1.]]*12)
    rates = torch.ones(12)
    tables = dict(average=torch.full((p.pp.LENGTH,12),.7),
                  prepare=torch.zeros(p.pm.WARM+1,10,12),grasp=torch.zeros(p.pm.HORIZON,21,12))
    tables["grasp"][:,0] = -.5
    tables["prepare"][:,0] = .4
    return p.Phase(Fixed(),tables,recipe,2,home,bounds,rates)


def measurements():
    return torch.tensor([[.406,0.,.01,.001,.35,.61,.42],[.47,0.,.01,.001,.35,.61,.42]])


class Phase(unittest.TestCase):
    def setUp(self):
        self.obs = {name:torch.zeros((2,*shape)) for name,shape in p.bc.INPUTS.items()}
        self.obs["cloud"][:,:,:,1] = -.70

    def test_switch_and_handoff(self):
        m = model("conditioned")
        x = measurements()
        with patch.object(p.pm,"measure",return_value=x):
            m.t = p.pm.WARM
            first = m(self.obs)
            self.assertTrue((first[:,:12]==.02).all())
            second = m(self.obs)
            self.assertTrue((second[0,:12]==-.02).all())
            self.assertTrue((second[1,:12]==.02).all())
            self.assertEqual(second[:,12].tolist(),[0.,.25])
            locked = m.at_stop.clone()
            x[0,0] = .6
            m.t = p.pm.WARM+p.pm.HORIZON
            self.assertEqual(float(m(self.obs)[0,12]),0.)
            self.assertTrue(torch.equal(m.at_stop,locked))
            self.assertEqual(float(m(self.obs)[0,12]),.25)
            self.assertEqual(m.first.tolist(),[p.pm.WARM+1,-1])

    def test_original_is_untouched(self):
        m = model("face")
        m.t = 125
        with patch.object(p.pm,"measure",return_value=measurements()):
            for _ in range(3):
                self.assertTrue((m(self.obs)==.25).all())

    def test_automatic_guard_limits_both_directions(self):
        m = model("average")
        arm = torch.linspace(-.995,.995,12)[None,:]
        out = p.toward(-arm,arm,m.home,m.limits,m.rates)
        self.assertLess(float((arm-out).abs().max()),.020001)
        self.assertTrue((out.abs()<arm.abs()).all())
        with patch.object(p.pm,"measure",return_value=measurements()):
            m.t = p.pm.WARM
            m(self.obs)
            step = m(self.obs)
            self.assertTrue((step[:,:12]==.02).all())
            self.assertTrue((step[0,12:]==0.).all())

    def test_privileged_state_is_rejected(self):
        with self.assertRaises(ValueError):
            model("conditioned")({**self.obs,"time":torch.zeros(2)})

    def test_early_previous_tick_does_not_count(self):
        m = model("conditioned")
        with patch.object(p.pm,"measure",return_value=measurements()):
            m.t = p.pm.WARM-1
            m(self.obs)
            m(self.obs)
            self.assertTrue((m.first==-1).all())
            m(self.obs)
            self.assertEqual(m.first.tolist(),[p.pm.WARM+1,-1])


if __name__=="__main__":
    unittest.main()
