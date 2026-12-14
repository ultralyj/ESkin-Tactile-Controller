import unittest

import numpy as np
import torch

from . import history_handoff as hand


class TestHistory(unittest.TestCase):
    def test_no_future(self):
        home = np.zeros(12,dtype=np.float32)
        limits = np.tile(np.array([-2.,1.],dtype=np.float32),(12,1))
        rates = np.ones_like(home)
        cmd = np.ones((6,2,12),dtype=np.float32)
        lengths = np.array([2,5])
        cmd[2:,0] = np.nan
        cmd[5:,1] = -100.
        out = hand.reconstruct(cmd,lengths,home,limits,rates)
        np.testing.assert_allclose(out[-1,:,1],[.04,.10],atol=1e-6,rtol=0)
        cmd[0,0] = -1.
        out = hand.reconstruct(cmd,lengths,home,limits,rates)
        np.testing.assert_allclose(out[-1,:,1],[0.,.10],atol=1e-6,rtol=0)
        cmd[1,0] = np.nan
        with self.assertRaises(ValueError):
            hand.reconstruct(cmd,lengths,home,limits,rates)

    def test_only_initial_previous(self):
        obs = {k:torch.rand((4,*v)) for k,v in hand.old.INPUTS.items()}
        previous = obs["proprio"].clone()
        adjusted = torch.ones((4,12))
        actor = hand.First(lambda o:o["proprio"],adjusted)
        initial = actor(obs)
        self.assertTrue(torch.equal(initial[:,:33],previous[:,:33]))
        self.assertTrue(torch.equal(initial[:,-14:-2],adjusted))
        self.assertTrue(torch.equal(initial[:,-2:],previous[:,-2:]))
        self.assertTrue(torch.equal(actor(obs),previous))
        with self.assertRaises(ValueError):
            actor(dict(obs,teacher=torch.rand(4,32)))


if __name__=="__main__":
    unittest.main()
