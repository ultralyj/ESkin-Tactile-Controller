"""Paired effect and actor checks for the P8 diagnostic."""
import unittest

import numpy as np
import torch

from . import width_proof as proof, width_trial as trial


def sample(drop=True,change=False,event=False):
    row = {k:False for k in proof.h.FIELDS}
    row.update(dropped=drop,wrist=event)
    stopped = np.zeros((100,1),bool)
    stopped[80:] = drop
    targets = np.zeros((100,1,14))
    poses = np.zeros((100,1,20))
    if change:
        targets[20:,0,3] = .02
        poses[20:,0,6] = .01
    return dict(rows=[row],steps=np.array([100]),dropped=stopped,
        ctrl=targets,qpos=poses,armor_impulse_Ns=np.zeros((100,1,9,2)))


def check(candidate,eligible=True,disagree=False):
    arms = dict(prior=sample(),park=sample(),again=sample(not disagree),narrow4=candidate)
    return proof.pair(arms,np.array([0]),np.array([20]),np.array([eligible]),np.arange(12),"narrow4")


class WidthCheck(unittest.TestCase):
    def test_no_credit_if_no_change(self):
        self.assertFalse(check(sample(False))["robust_saved"])
        self.assertEqual(check(sample(False))["not_verified"],[0])
        item = sample(False,True)
        item["qpos"][:] = 0.
        self.assertFalse(check(item)["robust_saved"])
        before = sample(False,True)
        before["ctrl"][:80] = 0.
        self.assertFalse(check(before)["robust_saved"])

    def test_three_drops_and_active(self):
        item = sample(False,True)
        self.assertEqual(check(item)["robust_saved"],[0])
        self.assertFalse(check(item,False)["robust_saved"])
        self.assertFalse(check(item,True,True)["robust_saved"])
        self.assertEqual(check(item,True,True)["disagreement"],[0])

    def test_risk_without_change_still_counted(self):
        stats = check(sample(False,False,True),False)
        self.assertEqual(stats["any_new"]["wrist"],[0])
        self.assertEqual(stats["inactive_new"]["wrist"],[0])
        self.assertFalse(stats["advance"])

    def test_only_current_sensor_and_latched_state(self):
        obs = dict(cloud=torch.zeros(2,2,128,6),skin=torch.zeros(2,44),proprio=torch.zeros(2,47))
        obs["cloud"][0,1,2,2] = -.24
        features = torch.tensor([[.40,0.,0.,0.,.4,.6,.4]]*2)
        beta = torch.zeros(21,12)
        beta[1,:] = .5
        args = features,beta,torch.zeros(12),torch.tensor([[-1.,1.]]*12),torch.ones(12)
        actor = trial.Width(2,*args)
        for i in range(40):
            action = actor(obs)
            self.assertTrue(torch.equal(action[0],torch.zeros(14)))
            self.assertAlmostEqual(float(action[1,0]),-.02*min(1.,(i+1)/25),places=6)
            self.assertTrue(torch.equal(action[:,12:],torch.zeros(2,2)))
            obs["cloud"][:] = -.25
            obs["proprio"][:,-14:] = action
        self.assertTrue(torch.equal(trial.Width(0,*args)(obs),action))
        with self.assertRaises(ValueError):
            actor(dict(**obs,teacher=torch.zeros(2,3)))


if __name__=="__main__":
    unittest.main()
