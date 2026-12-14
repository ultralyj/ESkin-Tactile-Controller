import unittest

import torch

from . import point_full as p
from . import point_lift as lift


class Full(unittest.TestCase):
    def setUp(self):
        n = sum(p.bc.WIDTHS)
        self.old = torch.zeros(3,n)
        rows = torch.arange(1,7).view(6,1).expand(6,n).half()
        labels = torch.arange(1,7).view(6,1).expand(6,24).float()/10
        pivot = torch.tensor([True,True,True,False,False,True])
        self.part = rows,labels,pivot

    def test_shards(self):
        anchor = p.Complete(self.old,[self.part],"anchors")
        active = p.Complete(self.old,[self.part],"rescues")
        self.assertEqual((len(anchor),len(active)),(5,9))
        x = anchor.index_select(0,torch.tensor([3,4,0,4]))
        y = active.index_select(0,torch.tensor([6,7,0,7]))
        self.assertTrue(torch.equal(x,y))
        self.assertEqual(x[:,0].tolist(),[4.,5.,0.,5.])
        torch.testing.assert_close(x[:,lift.PREV][:,0],torch.tensor([.4,.5,0.,.5]))
        self.assertTrue(torch.equal(x[:,lift.PREV],x[:,lift.ARM]))
        with self.assertRaises(ValueError):
            anchor.index_select(0,torch.tensor([-1]))

    def test_same_prefixes(self):
        idx = [dict(source=3,offset=0,length=2),dict(source=2,offset=2,length=4)]
        reduced,excluded = p.remaining(self.part,idx,{3,15})
        self.assertEqual(excluded,[3])
        self.assertEqual(len(reduced[0]),4)
        picked = reduced[0].index_select(0,torch.tensor([3,2]))
        self.assertEqual(picked[:,0].float().tolist(),[6.,5.])
        with self.assertRaises(ValueError):
            p.remaining(self.part,idx,{3,2})
        with self.assertRaises(ValueError):
            p.remaining(self.part,[idx[0],dict(idx[1],offset=1)],{3})

    def test_same_sampler(self):
        part = self.part
        index = [dict(source=4,offset=0,length=3),dict(source=5,offset=3,length=3)]
        short,_ = p.remaining(part,index,{4})
        def draw(recipe):
            mixed = p.Complete(self.old,[part],recipe)
            data = (mixed,[short]*4,None,None,None,None)
            return lift.draw(data,torch.Generator().manual_seed(41),None,False)[0]
        a,b = [draw(k) for k in p.RECIPES]
        self.assertTrue(torch.equal(a[128:],b[128:]))
        self.assertEqual(a.shape,b.shape)
        self.assertTrue((a[128:,0]>=4).all())
        self.assertFalse((a[:128,0]==1).any())
        self.assertTrue((b[:128,0]==1).any())


if __name__=="__main__":
    unittest.main()
