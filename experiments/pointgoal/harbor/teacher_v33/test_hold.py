"""Minimal mechanical unit checks for the stored preload controller."""
import unittest
import torch
from unittest.mock import patch
from . import test_carry
from .hold import Hold


class TestHold(unittest.TestCase):
    def setUp(self):
        data=test_carry.TestCarry()
        data.setUp()
        self.obs=data.obs
        self.c=Hold(data.c.env,data.c.actor)
        self.ids=data.ids
        self.c.env.p.ctrl[:,2:]=.07
        self.obs["grasp_adjust"][:,20]=1

    def step(self,done=False):
        c=self.c
        c.features(self.obs)
        cmd=c.act(self.obs,self.ids)
        c.env.p.ctrl[:,:2]=c.wheels
        c.env.p.ctrl[:,2:]+=(2*cmd[:,:12]-c.env.p.ctrl[:,2:]).clamp(-.032,.032)
        with patch("tacdex.edge.observe",return_value=(c.edge,c.face,None)):
            error,changed=c.after(c.expected,torch.full((16,),done,dtype=torch.bool))
        self.assertLessEqual(float(error.max()),1e-6)
        torch.testing.assert_close(cmd[:,12],c.base[:,12])
        self.assertTrue(torch.equal(cmd[self.ids==0],c.base[self.ids==0]))
        return changed

    def test_hold_limit_release(self):
        active=self.ids!=0
        changed=self.step()
        self.assertTrue((changed[active]>.03).all())
        for _ in range(10):
            self.step()
        torch.testing.assert_close(self.c.env.p.ctrl[active,2:],torch.full_like(self.c.hold[active],.07))
        self.obs["supported"].zero_()
        for _ in range(5):
            self.step()
        self.assertFalse(self.c.phase.logical_and(~self.c.ended).any())
        self.step(True)
        self.assertFalse(self.c.mix.any() or self.c.phase.any() or self.c.used.any())

    def test_normal_approach(self):
        self.obs["context"][:,31]=.2
        changed=self.step()
        self.assertFalse(changed.any())
        self.assertFalse(self.c.phase.any())


if __name__=="__main__":
    unittest.main()
