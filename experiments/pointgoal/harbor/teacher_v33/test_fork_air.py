"""Turn decision and evidence unit tests. No simulator is created."""
from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

from . import brake, fork_air as audit
from .bounded_rank import Bounded


def scene(src=2, **kw):
    row = dict(source=src,requested=0,changed=0,arm_changed=0,success=False,clean_carry=False,
               dropped=True,tipped=False,wrist=False,chassis=False,grasp_lifted=True)
    row.update(kw)
    return row


class ForkTests(unittest.TestCase):
    def setUp(self):
        self.f = scene()
        self.y = scene(requested=2,changed=2,arm_changed=2,success=True,clean_carry=True,dropped=False)
        self.act = dict(ok=True)

    def test_precommitted_actions_and_noop(self):
        x = torch.zeros(4,len(audit.NAMES))
        x[:,brake.SPEED] = .8
        x[:,brake.BETA] = .5
        x[:,brake.YAW] = 1.1
        x[:,audit.TURN] = torch.tensor([-.2,.2,-.3,0])
        x[2,brake.YAW] = 1.7
        actual = audit.decide(x,[Bounded(),Bounded()])
        self.assertEqual(actual[:,0].tolist(),[True,True,False,True])
        self.assertEqual(actual[:,1].tolist(),[True,False,False,False])
        self.assertFalse(actual[:,2:].any())
        with self.assertRaises(ValueError):
            audit.manifest([0,1,2,3],[1]*4,actual)
        with self.assertRaises(ValueError):
            audit.manifest([0,0],[1]*2,actual[:2])

    def test_failed_verdict_blocks_following_panels(self):
        first = audit.SOURCES["air01"]
        spec = dict(dev_seed=first,case_seed=first,noise=first+1,reset_seed=first+2)
        complete = dict(stage="finished",result="paired_forks_recorded")
        result = dict(spec=spec,new_tips=[],arms=dict(region=dict(events=dict(tipped=[]))),
                      choices_sha="sha",snapshot_sha="sha")
        with patch.object(audit,"sha",return_value="sha"),patch.object(audit,"read") as read:
            read.side_effect=[complete,result]
            audit.previous(Path("."),"air02",{})
            read.side_effect=[dict(stage="finished",result="stop_new_tips"),result]
            with self.assertRaises(ValueError):
                audit.previous(Path("."),"air02",{})
            read.side_effect=[complete,dict(result,new_tips=[1])]
            with self.assertRaises(ValueError):
                audit.previous(Path("."),"air02",{})

    def test_count_only_with_three_original_failures_and_valid_response(self):
        r = audit.result(self.f,self.f,self.f,self.y,self.act,None)
        self.assertTrue(r["gain"])
        for k in range(3):
            group = [self.f]*3
            group[k] = scene(success=True)
            item = audit.result(*group,self.y,self.act,None)
            self.assertFalse(item["gain"])
            self.assertIn("success",item["disagreement"])
        for ok,proof in ((False,None),(True,dict(first=5))):
            item = audit.result(self.f,self.f,self.f,self.y,dict(ok=ok),proof)
            self.assertFalse(item["gain"])

    def test_every_changed_baseline_matters(self):
        repeat = scene(clean_carry=True,success=True)
        y = scene(tipped=True,changed=1,arm_changed=1)
        r = audit.result(self.f,repeat,self.f,y,self.act,None)
        self.assertTrue(r["any_hit_loss"] and r["any_clean_loss"])
        self.assertFalse(r["original_loss"])
        self.assertIn("tipped",r["any_new_events"])
        with self.assertRaises(ValueError):
            audit.result(self.f,scene(src=4),self.f,y,self.act,None)

    def test_all_policies_share_original_if_rejected(self):
        plan = audit.manifest([2],[8],torch.tensor([[True,True,True,False]]))
        proof = audit.result(self.f,self.f,self.f,self.y,self.act,None)
        originals = [scene(k) for k in range(4)]
        both = deepcopy(originals)
        for arm in ("F",*audit.KEYS):
            r = audit.summarize(originals,[self.y],plan,[proof],arm)
            self.assertEqual(r["net"],int(arm not in ("F","second")))
            self.assertEqual(r["total"],4)
            self.assertEqual(r["dropped"],4-r["net"])
        self.assertEqual(originals,both)


if __name__ == "__main__":
    unittest.main()
