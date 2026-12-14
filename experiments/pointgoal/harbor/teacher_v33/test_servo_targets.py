import unittest

import torch
from torch import nn

from . import point_servo as policy, servo_targets as targets


class TestServoTargets(unittest.TestCase):
    def setUp(self):
        self.home=torch.tensor([-.1,.2]*6)
        self.limits=torch.tensor([[-1.,2.]]*12)
        self.rates=torch.arange(1,13)*.1
        self.start=self.home.expand(3,-1).clone()
        self.raw=torch.tensor([[1.]*12,[-1.]*12,[0.]*12])
        self.end=self.start+self.raw*(self.rates*targets.PERIOD)
        self.y=targets.normalize(self.end,self.home,self.limits)

    def test_normalize(self):
        initial=targets.normalize(self.start,self.home,self.limits)
        self.assertFalse(initial.any())
        torch.testing.assert_close(targets.radians(self.y,self.home,self.limits),self.end)

    def test_equivalence(self):
        result=targets.verify_path(self.start,self.end,self.raw,self.raw*.5,
                       self.y,self.raw,self.home,self.limits,self.rates)
        self.assertLess(max(result["max_error_per_substep_rad"]),1e-5)
        self.assertLess(max(result["max_error_to_log_rad"]),1e-5)

    def test_bad_label(self):
        with self.assertRaises(ValueError):
            targets.verify_path(self.start,self.end,self.raw,self.raw*.5,
                           -self.y,self.raw,self.home,self.limits,self.rates)
        with self.assertRaises(ValueError):
            targets.verify_path(self.start,self.end,self.raw,self.raw*.5,
                           self.y,self.raw*2,self.home,self.limits,self.rates)
        with self.assertRaises(ValueError):
            targets.verify_path(self.start,self.end+.1,self.raw,self.raw*.5,
                           self.y,self.raw,self.home,self.limits,self.rates)

    def test_deployment_uses_only_sensor_input(self):
        class Actor(nn.Module):
            def get_latent(self,obs):
                return obs["proprio"][:,:14]
        actor=Actor()
        actor.home,actor.limits=self.home,self.limits
        actor.mlp=nn.Identity()
        model=policy.Velocity(actor,self.rates)
        x={k:torch.zeros((3,*shape)) for k,shape in targets.source.INPUTS.items()}
        x["proprio"][:,:12]=self.raw*10
        x["proprio"][:,12:14]=.3
        action=model(x)
        self.assertEqual(action.shape,(3,14))
        torch.testing.assert_close(action[:,:12],self.y)
        torch.testing.assert_close(action[:,12:],torch.full((3,2),.3).tanh())
        x["proprio"][:,:12]=0.
        x["proprio"][:,-14:-2]=self.y
        torch.testing.assert_close(model(x)[:,:12],self.y)
        x["teacher"]=torch.zeros(3,5)
        with self.assertRaises(ValueError):
            model(x)


if __name__=="__main__":
    unittest.main()
