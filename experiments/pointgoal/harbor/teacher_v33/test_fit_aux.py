from unittest.mock import patch
import unittest

import numpy as np
import torch

from . import brake, error_labels, fit_aux as aux


class TestAux(unittest.TestCase):
    def test_minimum_includes_reset_not_padding(self):
        first = np.array([.01, .7, .3])
        e = np.array([[.3,.4,.2],[.1,.19,.42],[.2,0,.1]])
        np.testing.assert_array_equal(error_labels.distances(first,e,np.array([3,2,3])),[.01,.19,.1])
        with self.assertRaises(ValueError):
            error_labels.distances(first,e,np.array([0,3,3]))

    def test_no_reward_for_closer_than_two_cm(self):
        error = torch.tensor([[.012,.019],[.02, .02],[.1, 1.],[.01,0.]])
        t = error_labels.transform(error)
        self.assertEqual(t[[0,1,3]].abs().max(),0.)
        self.assertEqual(t[2,1],1.)
        self.assertTrue(.5<t[2,0]<.6)
        with self.assertRaises(ValueError):
            error_labels.transform(torch.ones(4,3))

    def test_fixed_baselines_and_risk(self):
        def report(n, bad=0):
            return {"out_of_fold":dict(threshold=.35,chosen=60,good=n,harm=bad,anchors=0)}
        data = {k:{"first.pt":report(36),"second.pt":report(40)} for k in aux.ARMS}
        self.assertEqual(aux.choose(data),"binary")
        data["binary"]["second.pt"] = report(39)
        self.assertEqual(aux.choose(data),"distance")
        data["distance"]["first.pt"] = report(49,1)
        self.assertIsNone(aux.choose(data))

    def test_rank_excludes_distance_and_unverified_actions(self):
        x = torch.zeros(5,32)
        x[:,brake.SPEED]=.7
        x[:,brake.BETA]=.55
        x[0,brake.SPEED]=.49
        m = aux.Selector()
        before = m.rank(x)
        with torch.no_grad():
            m.head[-1].weight[3:].fill_(100.)
        torch.testing.assert_close(before,m.rank(x),rtol=0,atol=0)
        self.assertEqual(m.rank(x)[0].max(),-2.)
        self.assertEqual(m.rank(x)[:,[0,2,3,4]].max(),-2.)
        self.assertGreater(m.rank(x)[1,1],-2.)
        self.assertEqual(aux.design(x).shape,(5,22))

    def test_mask_changes_gradient_only_when_enabled(self):
        torch.manual_seed(8)
        x = torch.rand(12,32)
        y = torch.zeros(12,13)
        y[:4,1], y[4:6,6], y[5:7,10] = 1,1,1
        z = y.clone()
        z[:,11:] = 1.
        enabled = torch.tensor(aux.approach.ONLY_PIVOT)
        with patch.object(aux.ranker,"STEPS",3):
            def run(mode, target):
                return aux.fit(x,target,enabled,3312303,lambda:None,mode)[0](x)[:,:3]
            torch.testing.assert_close(run("binary",y),run("binary",z),rtol=0,atol=0)
            self.assertFalse(torch.equal(run("distance",y),run("distance",z)))

    def test_full_calibration_and_online_form(self):
        from . import aux_check, more_check
        torch.manual_seed(2)
        x = torch.rand(30,32)
        x[:,brake.SPEED] = .7
        x[:,brake.BETA] = .55
        x[0,brake.SPEED] = .4
        y = torch.zeros(30,13)
        y[:15,1] = 1
        y[15:18,6] = 1
        y[16:19,10] = 1
        y[:,11:] = torch.rand(30,2)
        def worker(a,b,allow,seed,check):
            return aux.fit(a,b,allow,seed,check,"distance")
        with patch.object(aux.ranker,"STEPS",3):
            model,report,evidence = aux.ranker.fit_one(x,y,{"allowed":aux.approach.ONLY_PIVOT},
                                                       aux.ranker.SEEDS[0],lambda:None,worker)
        self.assertEqual(report["supervised_updates"],18)
        self.assertTrue(torch.equal(evidence["targets"],y))
        self.assertEqual(len(set(evidence["fold"].tolist())),5)
        self.assertTrue(torch.isfinite(evidence["scores"]).all())
        selected = more_check.compare(x,[model]*6)
        self.assertEqual(selected.shape,(30,len(aux_check.KEYS)))
        self.assertFalse(selected[0].any())
        self.assertTrue(torch.equal(selected[:,2],selected[:,6]))
