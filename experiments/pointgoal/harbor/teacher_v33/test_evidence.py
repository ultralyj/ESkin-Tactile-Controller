"""Acceptance tests for the action-only stage. No optimizer is constructed."""
from copy import deepcopy
import unittest
import numpy as np

from .evidence import judge, physical, proposals


class TestEvidence(unittest.TestCase):
    def setUp(self):
        f = dict(success=False,clean_carry=False,wrist=False,chassis=False,tipped=False,arm_changed=0)
        self.picks = [dict(source=i,action=int(i<4)) for i in range(6)]
        self.runs = [[dict(**r,F=f.copy(),Y=dict(f,success=bool(r["action"]),clean_carry=bool(r["action"]),
                                                 arm_changed=r["action"]),
                           response=dict(ok=True) if r["action"] else None) for r in self.picks]
                     for _ in range(2)]

    def test_pair_check(self):
        self.assertTrue(judge(self.picks,self.runs)["passed"])
        for key in ("wrist","chassis","tipped"):
            runs=deepcopy(self.runs)
            runs[0][0]["Y"][key]=True
            self.assertFalse(judge(self.picks,runs)["passed"])
        self.runs[1][0]["response"]["ok"]=False
        self.assertFalse(judge(self.picks,self.runs)["passed"])

    def test_keep_success(self):
        self.runs[0][4]["F"]["success"]=True
        self.assertFalse(judge(self.picks,self.runs)["passed"])

    def test_no_single_replay_or_blocked(self):
        actions=[dict(action=i,repeats=[dict(hit=bool(i),clean=bool(i),added=[],arm_changed=i,changed=i)
                                         for _ in range(2)]) for i in range(6)]
        actions[1]["repeats"][1]["clean"]=False
        self.assertEqual(proposals(actions,{2,3}),[4,5])
        self.assertEqual(proposals(actions[:3],{3,4,5}),[2])
        with self.assertRaises(ValueError):
            proposals(actions[:3],{4,5})
        with self.assertRaises(ValueError):
            proposals(actions[:4],{4,5})
        actions[4]["repeats"][0]["changed"]=0
        self.assertEqual(proposals(actions,{2,3}),[5])
        actions[0]["repeats"][0]["hit"]=True
        self.assertEqual(proposals(actions,set()),[])

    def test_require_joint_and_servo(self):
        ctrl=np.zeros((16,2,14))
        q=np.zeros((16,2,36))
        ctrl[6,1,2:]=.01
        args=(ctrl,q,[4,4],[16,16],[45,45],0,1,list(range(17,29)))
        self.assertFalse(physical(*args)["ok"])
        q[7,1,17]=.001
        self.assertTrue(physical(*args)["ok"])
        q[3,1,17]=.1
        with self.assertRaises(ValueError):
            physical(*args)

    def test_both_seeds_must_pass(self):
        from .review import _paired
        def sample(n):
            return dict(clean=[1+3*i for i in range(n)], changed_cases=list(range(96)),
                        comparison=dict(eligible=n>=3, lost=[], new_events=dict(wrist=[]),
                                        changes=dict(hit=n)))
        groups=[dict(F=sample(0),Frepeat=sample(0),first=sample(6),second=sample(4)) for _ in range(3)]
        self.assertEqual(_paired(groups)["status"],"confirmed")
        groups[1]["second"]["comparison"]["new_events"]["wrist"]=[20]
        self.assertEqual(_paired(groups)["status"],"failed")


if __name__=="__main__":
    unittest.main()
