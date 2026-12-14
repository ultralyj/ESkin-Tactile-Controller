import unittest

import numpy as np
import torch

from . import phase_hold as h


class Driver:
    def __init__(self):
        self.first = torch.full((96,),-1,dtype=torch.long)
        self.high = torch.zeros(96,dtype=torch.long)

    def __call__(self,obs):
        if len(obs["proprio"])!=96:
            raise ValueError("Must preserve width")
        return obs["proprio"][:,-14:]+.5


class Hold(unittest.TestCase):
    def test_eligible_nonterminal_only(self):
        ids,t = h.eligibility([90,100,-1,123],np.array([219,228,1000,600]))
        self.assertEqual(ids.tolist(),[0,3])
        self.assertEqual(t[ids].tolist(),[218,251])
        with self.assertRaises(ValueError):
            h.eligibility([22],np.array([22]))

    def test_resumes_own_observation_and_latch(self):
        src = torch.tensor([67,73,94])
        z = dict(high=torch.tensor([3,4,5]),latched=torch.tensor([5,-1,7]))
        obs={k:torch.zeros((3,*shape)) for k,shape in h.p6.bc.INPUTS.items()}
        prev = torch.linspace(-.2,.2,42).reshape(3,14)
        obs["proprio"][:,-14:] = prev
        for key in h.KEYS:
            driver = Driver()
            rule = h.Resume(driver,src,z,key)
            v = rule(obs)
            self.assertTrue(torch.equal(driver.first[src],z["latched"]))
            self.assertTrue(torch.equal(driver.high[src],z["high"]))
            self.assertTrue(torch.equal(v[:,:12],prev[:,:12] if key in h.KEYS[2:] else prev[:,:12]+.5))
            self.assertTrue(torch.equal(v[:,12:],torch.zeros_like(v[:,12:]) if key=="park" else prev[:,12:]+.5))

    def test_only_credit_motion_before_drop_on_all_controls(self):
        n = 10
        zeros = np.zeros((n,1,14))
        pos = np.zeros((n,1,36))
        base = dict(steps=np.array([n]),ctrl=zeros.copy(),qpos=pos.copy(),applied_action_50hz=zeros.copy(),
              dropped=np.zeros((n,1),bool),rows=[{k:k=="dropped" for k in h.FIELDS}])
        base["dropped"][7:] = True
        trial = {**base,"rows":[{k:False for k in h.FIELDS}]}
        controls = [base,base,base,trial,trial]
        join = dict(steps=np.full(4,n),branch_frame=np.full(4,3),source=np.zeros(4,int),
            qpos=np.repeat(pos,4,1),ctrl=np.repeat(zeros,4,1),applied_action_50hz=np.repeat(zeros,4,1))
        def proof():
            return h.paired(controls,base,join,np.arange(12),"park")
        self.assertEqual(proof()["unverified_saved"],[0])
        base["ctrl"][3:,0,3] = .002
        base["qpos"][7:,0,4] = .001
        self.assertEqual(proof()["robust_saved"],[])
        base["qpos"][6,0,4] = .001
        self.assertEqual(proof()["robust_saved"],[0])
        controls[2] = trial
        self.assertEqual(proof()["robust_saved"],[])
        join["ctrl"][3:,3,2] = 1.e-4
        with self.assertRaises(ValueError):
            proof()

    def test_invalid_mode(self):
        with self.assertRaises(ValueError):
            h.intervene(torch.zeros(2,14),torch.zeros(2,14),"unknown")


if __name__=="__main__":
    unittest.main()
