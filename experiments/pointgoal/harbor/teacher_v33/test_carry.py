"""CPU checks for the transition controller."""
import unittest
from unittest.mock import patch

import torch
from harbor.teacher_review_v31.test_control import TestControl as Fixtures
from .carry import Carry


class TestCarry(unittest.TestCase):
    def setUp(self):
        base=Fixtures()
        base.setUp()
        self.obs=base.obs
        self.c=Carry(base.c.env,base.c.actor)
        self.c.env.p.rates=torch.full((16,12),1.6)
        self.obs.update(proprio=torch.zeros(16,47),skin=torch.zeros(16,44),
                        armor_trim=torch.zeros(16,31))
        self.obs["context"][:,31]=.9
        self.obs["context"][:,28]=.1
        self.obs["armor_trim"][:,9]=1.
        self.ids=torch.arange(16)%6

    def step(self,done=False):
        c=self.c
        c.features(self.obs)
        cmd=c.act(self.obs,self.ids)
        c.env.p.ctrl[:,:2].copy_(c.wheels)
        with patch("tacdex.edge.observe",return_value=(c.edge,c.face,None)):
            error,_=c.after(c.expected,torch.full((16,),done,dtype=torch.bool))
        self.assertLessEqual(float(error.max()),1e-6)
        torch.testing.assert_close(cmd[:,12],c.base[:,12])
        self.assertTrue(torch.equal(cmd[self.ids==0],c.base[self.ids==0]))
        return cmd

    def test_terminal_selection_and_observation_isolation(self):
        self.obs["context"][:,28]=.32
        for _ in range(4):
            self.assertTrue(torch.equal(self.step(),self.c.base))
        self.obs["context"][:,28]=.14
        action=self.step()
        self.assertTrue((action[self.ids>=2,13]!=self.c.base[self.ids>=2,13]).all())
        self.assertTrue((self.obs["armor_trim"][:,9]==1.).all())
        self.assertTrue((action[self.ids>=3,:12]!=0).any(1).all())
        self.assertFalse(self.c.ready_mask[self.ids!=0].any())

    def test_no_action_before_carry_or_on_small_angles(self):
        self.obs["grasp_adjust"][:,20]=0.
        self.assertTrue(torch.equal(self.step(),self.c.base))
        self.obs["grasp_adjust"][:,20]=1.
        self.obs["context"][:,31]=.1
        self.assertTrue(torch.equal(self.step(),self.c.base))
        self.assertFalse(self.c.phase.any())

    def test_loss_and_termination(self):
        for _ in range(15):
            self.step()
        self.obs["supported"].zero_()
        for _ in range(18):
            x=self.c.arm_diff.abs()
            self.step()
            self.assertTrue((self.c.arm_diff.abs()<=x).all())
        self.assertFalse(self.c.arm_gate.any())
        self.assertFalse(self.c.drive_gate.any())
        self.step(True)
        for x in [self.c.phase,self.c.arm_diff,self.c.used,self.c.blend,self.c.ended]:
            self.assertFalse(x.any())


if __name__=="__main__":
    unittest.main()
