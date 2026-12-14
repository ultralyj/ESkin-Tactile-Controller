"""Checks for student handoff with no teacher or future state in the decision."""
from unittest.mock import patch
import unittest

import numpy as np
import torch

from . import transport_pair as proof, transport_fork as fork


class ForkTests(unittest.TestCase):
    def test_point_gate_and_rate(self):
        self.assertEqual(proof.WAIT, 17)
        with patch.object(fork.trial.fit, "inputs", lambda cloud: torch.ones((len(cloud),34))):
            actor = fork.Drive(lambda x: x[:, :2], torch.tensor(fork.trial.LIMITS))
            obs = dict(cloud=torch.zeros(3,2,128,6), proprio=torch.zeros(3,47), skin=torch.zeros(3,44))
            obs["proprio"][:, -14:-2] = .2
            obs["cloud"][1,1,:,2] = -.24
            obs["cloud"][2,0,:,2] = -.23
            for _ in range(17):
                self.assertFalse(actor(obs)[:,12:].any())
            first = actor(obs)
            torch.testing.assert_close(first[0,12:],torch.tensor(fork.trial.LIMITS))
            self.assertFalse(first[1:,12:].any())
            torch.testing.assert_close(first[:,:12],obs["proprio"][:,-14:-2])
            obs["cloud"].zero_()
            obs["cloud"][0,0,:,2] = -.21
            obs["proprio"][:,-14:] = first
            self.assertFalse(actor(obs)[:,12:].any())
            obs["cloud"].zero_()
            self.assertFalse(actor(obs)[:,12:].any())

    def test_relative_to_both_and_before_harm(self):
        a,b,c = [dict(qpos=np.zeros((10,1,3))) for _ in range(3)]
        c["qpos"][3:,0,1] = .008
        b["qpos"][3:7,0,1] = .006
        self.assertEqual(proof.distance_start([a,b],c,0,1,8),7)
        self.assertLess(proof.distance_start([a,b],c,0,1,7),0)

    def test_actual_switch_with_equal_sensors(self):
        def make():
            x = {k:np.zeros((28,1,14)) for k in proof.prior.DYNAMIC}
            x["steps"] = np.array([28])
            return x
        a,b,c = make(),make(),make()
        sensor = np.zeros((18,4,30))
        good = lambda: proof.consistent([a,b],c,0,3,20,sensor,2)
        self.assertFalse(good())
        c["applied_action_50hz"][20,0,12] = .04
        self.assertTrue(good())
        sensor[-1,1,6] = .0001
        self.assertFalse(good())
        sensor.fill(0)
        b["qpos"][19,0,1] = .001
        self.assertFalse(good())
        b["qpos"].fill(0)
        c["applied_action_50hz"][20,0,2] = .002
        self.assertFalse(good())


if __name__=="__main__":
    unittest.main()
