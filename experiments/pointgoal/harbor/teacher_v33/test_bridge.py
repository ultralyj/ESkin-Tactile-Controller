"""Check continuity with both a transfer and a real contact break."""
import unittest

import numpy as np
import torch

from . import bridge


class TestBridge(unittest.TestCase):
    def setUp(self):
        self.ids=torch.arange(2)
        self.g=bridge.Continuous(self.ids)
        self.true=self.ids>=0
        self.false=~self.true
        self.g.available=self.true
        self.f=torch.ones(2)
        self.yes=self.ids==1

    def step(self,raw=True,load=1.,parked=False,loss=0):
        return self.g.manage(self.yes,self.true,self.true if parked else self.false,
                             self.true if raw else self.false,self.ids*0+loss,
                             self.f*3,self.f*load,self.f*.2)

    def test_continuous(self):
        for _ in range(4):
            self.step()
        for k in range(40):
            _,begin,extend,park,close=self.step(False,loss=min(k,4))
            self.assertEqual(begin.tolist(),[False,k==0])
            self.assertTrue(torch.equal(extend,self.yes))
            self.assertFalse((park|close).any())
        _,_,extend,park,close=self.step(False,loss=4)
        self.assertTrue(torch.equal(park,self.yes))
        self.assertFalse(extend.any())
        self.step()
        self.assertFalse(self.step(False)[1].any())

    def test_real_loss(self):
        for _ in range(4):
            self.step()
        self.assertTrue(self.step(False)[1][1])
        _,_,extend,park,close=self.step(False,load=.2,loss=1)
        self.assertFalse(extend.any() or park.any())
        self.assertEqual(self.g.missing.tolist(),[2,2])
        self.assertTrue(close[1])
        for _ in range(10):
            self.step()
        self.assertFalse(self.step(False)[1].any())

    def test_no_bridging_after_park(self):
        for _ in range(8):
            self.step()
        self.assertFalse(self.step(False,parked=True)[2].any())

    def test_audits_raw_impulse_and_trigger(self):
        log=np.zeros((21,1,9))
        log[:,0,:4]=[1.,1.,.18,1.]
        log[8,0,4]=1.
        log[8:14,0,5]=1.
        log[14,0,6]=1.
        log[14,0,8]=1.
        prior=np.ones((25,1),bool)
        prior[10:]=False
        impulse=np.zeros((25,1,4,2))
        impulse[:,:,:2]=[1.,.5]
        def check():
            return bridge.confirm_window(log,prior,impulse,1.,2,23,0)
        self.assertEqual(check(),(10,6,0.,16))
        impulse[6,0,0,0]=0.
        with self.assertRaises(AssertionError):
            check()
        impulse[6,0,0,0]=1.
        prior[9]=False
        with self.assertRaises(ValueError):
            check()


if __name__=="__main__":
    unittest.main()
