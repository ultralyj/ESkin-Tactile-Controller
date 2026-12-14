import unittest

import numpy as np
import torch

from . import rise_trial as exp


class LinearPads:
    def points(self,q):
        return q.reshape(-1,2,6)[:,:,:3].copy()


class Degenerate:
    def points(self,q):
        return np.zeros((len(q),2,3))


class RiseTests(unittest.TestCase):
    def setUp(self):
        self.q = np.zeros((4,12))
        self.q[:,0] = -.2
        self.q[:,6] = .2
        self.limits = np.tile([-.5,.5],(12,1))
        self.rates = np.ones(12)
        self.height = np.array([0.,.020,.045,.060])

    def solve(self,model):
        return exp.gate.solve(model,self.q,self.height,self.limits,self.rates)

    def test_height_and_span(self):
        seq,valid,peak = self.solve(LinearPads())
        self.assertEqual(seq.shape,(17,4,12))
        self.assertTrue(valid.all())
        self.assertLess(peak[:,:3].max(),1.e-8)
        np.testing.assert_allclose(seq[-1,:,2],self.height,atol=1.e-7)
        np.testing.assert_allclose(seq[:,:,6]-seq[:,:,0],.4,atol=1.e-7)
        np.testing.assert_allclose(seq[:,:,8],seq[:,:,2])

    def test_singular_rate_and_range(self):
        seq,ok,_ = self.solve(Degenerate())
        self.assertFalse(ok.any())
        np.testing.assert_allclose(seq[0],self.q,atol=1.e-7)
        self.rates[8] = .1
        seq,ok,_ = self.solve(LinearPads())
        self.assertEqual(ok.tolist(),[True,True,False,False])
        self.rates[8] = 1.
        self.limits[2,1] = .03
        seq,ok,_ = self.solve(LinearPads())
        self.assertEqual(ok.tolist(),[True,True,False,False])
        # Rejected rows must hold from the beginning, including intermediate commands.
        np.testing.assert_allclose(seq[:,2:,:],np.broadcast_to(self.q[2:],(17,2,12)),atol=1.e-7)

    def test_floor_and_goal(self):
        x = torch.zeros((4,2,128,6))
        x[:,1,:,2] = torch.tensor([-.1,.02,.11,-.24])[:,None]
        torch.testing.assert_close(exp.gate.requests(x,"goal"),torch.tensor([0.,.02,.06,0.]))
        torch.testing.assert_close(exp.gate.requests(x,"rise"),torch.tensor([.06,.06,.06,0.]))
        self.assertFalse(exp.gate.requests(x,"again").any())
        x[1,0,0,2] = -.21
        self.assertEqual(float(exp.gate.requests(x,"goal")[1]),0.)

    def test_pool_guard(self):
        d = {k:dict(n=100,valid=100) for k in range(4)}
        self.assertTrue(exp.gate.gate(d))
        d[2]["valid"] = 89
        self.assertFalse(exp.gate.gate(d))
        for r in d.values():
            r["valid"] = 94
        self.assertFalse(exp.gate.gate(d))
        self.assertFalse(exp.gate.gate({}))

    def test_count_only_sustained_recovery(self):
        scores = [dict(landed=False,regrasp=False,**{k:False for k in exp.proof.old.METRICS})
                  for _ in range(6)]
        scores[0]["landed"] = True
        scores[1]["chassis"] = True
        scores[2]["regrasp"] = True
        scores[3]["dropped"] = True
        result = exp.proof.save_criteria(dict(robust_saved=list(range(6))),scores,list(range(5)))
        self.assertEqual(result,[4])

    def test_late_regrip_is_not_uninterrupted(self):
        z = dict(steps=np.array([40]),height_m=np.full((40,1),.12),
                 armor_impulse_Ns=np.ones((40,1,4,2)))
        self.assertTrue(exp.proof.uninterrupted(z,0,7))
        z["armor_impulse_Ns"][20,0,[1,3],1] = 0.
        self.assertFalse(exp.proof.uninterrupted(z,0,7))
        self.assertTrue(exp.proof.uninterrupted(z,0,21))
        self.assertFalse(exp.proof.uninterrupted(z,0,40))


if __name__=="__main__":
    unittest.main()
