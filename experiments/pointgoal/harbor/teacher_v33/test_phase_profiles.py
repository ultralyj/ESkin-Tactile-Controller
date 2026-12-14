import unittest

import torch

from . import phase_profiles as pp


def fake():
    rng = torch.Generator().manual_seed(197)
    groups = {}
    for key in pp.pm.fm.SOURCES:
        x = torch.rand((64,7),generator=rng)
        x[:,0] = .406
        x[:,1:3] *= .018
        x[:,4:7] = (x[:,4:7]-.5)*.12+torch.tensor([.4,.6,.4])
        y = x[:,4,None,None].repeat(1,pp.LENGTH,12)
        y[:,pp.pm.WARM+1:] += x[:,2,None,None]
        groups[key] = dict(x=x,y=y)
    return groups


class Profiles(unittest.TestCase):
    def test_basis(self):
        x = torch.rand(5,7)
        y = x.clone()
        y[:,:4] = -1.
        self.assertTrue(torch.equal(pp.basis(x,True),pp.basis(y,True)))
        self.assertFalse(torch.equal(pp.basis(x,False),pp.basis(y,False)))
        self.assertEqual(pp.basis(x,True).shape,(5,10))
        self.assertEqual(pp.basis(x,False).shape,(5,21))

    def test_fold_is_separate(self):
        groups = fake()
        s = pp.cross(groups)
        first = next(iter(groups))
        self.assertTrue(all(a["passed"] for a in s.values()))
        groups[first]["y"] *= -1
        self.assertFalse(pp.cross(groups)[first]["passed"])

    def test_insufficient_groups(self):
        g = fake()
        g.pop(next(iter(g)))
        with self.assertRaises(ValueError):
            pp.cross(g)

    def test_failed_source(self):
        group = next(iter(fake().values()))
        group["x"][0,0] = float("inf")
        with self.assertRaises(ValueError):
            pp.fit([group])


if __name__=="__main__":
    unittest.main()
