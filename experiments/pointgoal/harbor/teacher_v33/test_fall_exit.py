"""The post-loss trial sees only past and present point clouds."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import fall_exit as testee
from . import fall_panel, fall_fault


class ExitTests(unittest.TestCase):
    def setUp(self):
        self.heights = torch.zeros((18,5,2))
        self.heights[:,:,1] = .12
        self.heights[4:9,:,0] = .15
        self.heights[8,1,0] = 0. # Only four high frames
        self.heights[:,2,1] = .04 # Ground goal
        self.heights[10:15,3,0] = .15
        self.heights[:,4,0] = .10 # Never fell

    def test_sensor_only(self):
        cloud = torch.full((5,2,128,6),3.)
        cloud[:,:,40,2] = self.heights[5]-.25
        torch.testing.assert_close(testee.minima(cloud),self.heights[5])
        with self.assertRaises(ValueError):
            testee.minima(cloud[:,:1])

    def test_trigger_timing_and_hysteresis(self):
        alarm = testee.Alarm(torch.arange(5))
        activations = torch.stack([alarm.update(frame) for frame in self.heights])
        self.assertEqual(activations.nonzero().tolist(),[[10,0],[16,3]])
        replay = testee.reconstruct(self.heights.numpy(),np.zeros(5,int),np.full(5,18))
        np.testing.assert_array_equal(replay,activations.cumsum(0).numpy()>0)
        late = testee.reconstruct(self.heights.numpy(),np.full(5,5),np.full(5,12))
        self.assertFalse(late.any())

    def test_invalid_depth(self):
        alarm = testee.Alarm(torch.arange(5))
        self.heights[7,0,0] = float("nan")
        for frame in self.heights:
            alarm.update(frame)
        self.assertTrue(alarm.invalid[0])
        self.assertFalse(alarm.latched[0])
        with self.assertRaises(ValueError):
            testee.reconstruct(self.heights.numpy(),np.zeros(5,int),np.full(5,18))

    def test_guard_authority(self):
        a = np.zeros((12,3,25),dtype=np.float32)
        a[4:,1,22:24] = 1.
        a[3,1,6] = a[3,1,8] = .2
        a[4,1,2] = .15
        start,stop = np.zeros(3,int),np.full(3,12)
        def validate(values):
            testee.audit({"audit":values},start,stop)
        validate(a)
        broken = a.copy()
        broken[4,1,2]=.1
        with self.assertRaises(ValueError):
            validate(broken)
        broken = a.copy()
        broken[8,1,22:24]=0.
        with self.assertRaises(ValueError):
            validate(broken)
        a[3,2,14] = .2
        with self.assertRaises(ValueError):
            validate(a)

    def test_reconstructed_before_action_and_drift(self):
        values=self.heights.numpy()
        z=dict(steps=np.full(5,18,int),branch_frame=np.zeros(5,int),audit=np.zeros((18,5,25)),
               delta=np.zeros((18,5)),
               qpos=np.zeros((18,5,24)),ctrl=np.zeros((18,5,14)),
               dropped=np.zeros((18,5),bool),tipped=np.zeros((18,5),bool))
        z["audit"][10:,0,22:24]=1.
        active=np.array([True,False,False,False,True])
        with patch.object(testee.np,"load") as mock:
            mock.return_value.__enter__.return_value=z
            proofs=testee.certify("local",values,active)
            self.assertEqual(proofs[0]["alarm"],10)
            self.assertTrue(proofs[0]["activated"])
            self.assertEqual(proofs[3]["alarm"],16)
            self.assertFalse(proofs[3]["activated"])
            z["ctrl"][11,0,2]=.02
            with self.assertRaises(ValueError):
                testee.certify("local",values,active)
            z["ctrl"][11,0,2]=0
            z["audit"][9,0,22:24]=1
            with self.assertRaises(ValueError):
                testee.certify("local",values,active)

    def test_exit_safety_attribution(self):
        f=dict(source=4,changed=0,requested=0,success=False,clean_carry=False,wrist=True,
               tipped=False,chassis=True,dropped=True)
        y=dict(f,changed=1,chassis=False)
        cert=dict(alarm=20,activated=True,drift=0.,guard_steps=0,stopped_steps=1,final_command=0.,effect=21)
        times=dict(chassis=[25,29,25])
        result=fall_panel.comparison(f,f,f,y,cert,times)
        self.assertEqual(result["prevented"],["chassis"])
        for t in (25,26,None):
            no=fall_panel.comparison(f,f,f,y,dict(cert,effect=t),times)
            self.assertFalse(no["prevented"])
            self.assertEqual(no["unconfirmed"],["chassis"])
        self.assertFalse(fall_panel.comparison(f,f,f,dict(y,changed=0),cert,times)["prevented"])
        other=dict(f,chassis=False,success=True)
        result=fall_panel.comparison(f,other,f,dict(y,tipped=True),cert,times)
        self.assertFalse(result["prevented"])
        self.assertEqual(result["added"],["tipped"])
        self.assertTrue(result["loss"])

    def test_no_tip_in_all_lanes_is_not_a_rescue(self):
        scores=[dict(wrist=False,chassis=False,tipped=False,dropped=True,clean_carry=False,
                     success=False,changed=k%3==2,arm_changed=k%3==2) for k in range(3*fall_fault.N)]
        proofs=[dict(activated=k%3==2,drop=4,alarm=5,travel_after_drop_m=.01,drift=0.,
                    effect=6 if k%3==2 else None,
                    final_command=0.,stopped_steps=4,guard_steps=0) for k in range(3*fall_fault.N)]
        result=fall_fault.summary(scores,proofs)
        self.assertTrue(result["passed"])
        self.assertFalse(result["paired"]["tipped"]["reproduced"])
        self.assertEqual(result["paired"]["tipped"]["both_present_exit_absent"],0)
        scores[0]["tipped"]=scores[1]["tipped"]=True
        self.assertEqual(fall_fault.summary(scores,proofs)["paired"]["tipped"]["both_present_exit_absent"],1)


if __name__ == "__main__":
    unittest.main()
