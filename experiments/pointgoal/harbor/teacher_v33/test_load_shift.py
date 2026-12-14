"""A one-shot alternative to stopping on a transient sign change in vertical load."""
import unittest

import torch

from .load_shift import Grace, LIMIT


class ShiftTests(unittest.TestCase):
    def test_single_brief_grace(self):
        g=Grace(torch.arange(2))
        yes=torch.ones(2,dtype=torch.bool)
        no=~yes
        one=torch.ones(2)
        for step in range(5+LIMIT):
            good,begin,extend,stop,_=g.manage(torch.tensor([True,False]),yes,no,no,
                torch.full((2,),min(step,4)),one,one,one)
            self.assertTrue(good.all())
            self.assertEqual(begin.tolist(),[step==4,False])
            self.assertEqual(extend.tolist(),[4<=step<4+LIMIT,False])
            self.assertEqual(stop.tolist(),[step==4+LIMIT,False])
        for step in range(8):
            _,begin,extend,_,_=g.manage(yes,yes,no,no,torch.full((2,),4),one,one,one)
            self.assertFalse(begin[0] or extend[0])

    def test_contact_gate_and_loss(self):
        g=Grace(torch.arange(6))
        yes=torch.ones(6,dtype=torch.bool)
        no=~yes
        one=torch.ones(6)
        for i in range(5):
            normal,load,height=one.clone(),one.clone(),one.clone()
            normal[1]=.4
            load[2:4]=torch.tensor([.7,1.4])
            height[4]=.035
            _,begin,extend,_,_=g.manage(yes,yes,~torch.tensor([1,1,1,1,1,0]).bool(),no,
                                           torch.full((6,),i),normal,load,height)
        self.assertEqual(begin.nonzero().flatten().tolist(),[0])
        self.assertTrue(extend[0])
        _,_,extend,park,_=g.manage(yes,yes,no,no,torch.zeros(6),one*0.,one,one)
        self.assertTrue(park[0])
        self.assertFalse(extend.any())

    def test_raw_recovery_does_not_force_stop(self):
        g=Grace(torch.arange(1))
        yes=torch.ones(1,dtype=torch.bool)
        no=~yes
        one=torch.ones(1)
        for step in range(5):
            g.manage(yes,yes,no,no,one*step,one,one,one)
        _,_,extend,stop,closed=g.manage(yes,yes,no,yes,one*0,one*.4,one,one)
        self.assertTrue(closed.item())
        self.assertFalse(extend.item() or stop.item())


if __name__=="__main__":
    unittest.main()
