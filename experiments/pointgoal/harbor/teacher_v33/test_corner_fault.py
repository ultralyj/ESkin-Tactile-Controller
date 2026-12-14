import unittest
from unittest.mock import patch

import torch

from . import corner_fault as c


class CornerFaultTests(unittest.TestCase):
    def test_only_loaded_closing_rapidly(self):
        prior = torch.tensor([.95,-.76,.70,.9,.94,.9])
        radius = torch.tensor([.55,.56,.56,.57,.54,.55])
        change = torch.tensor([.04,.04,.04,.04,.035,.04])
        valid = torch.tensor([True]*5+[False])
        self.assertEqual(c.trigger(valid,radius,change,prior).tolist(),[True,True,False,False,False,False])

    def test_taper_cannot_reverse_or_enlarge(self):
        yaw = torch.tensor([.9,-1.,.01,.8,-.6])
        prev = torch.tensor([.89,-.9,.7,-.05,.01])
        torch.testing.assert_close(c.limited(yaw,prev),torch.tensor([.81,-.82,.01,0.,0.]))

    def test_controls_agree_and_effect_precedes_event(self):
        events = {k:None for k in (*c.HAZARDS,"dropped")}
        history = []
        for i in range(5):
            for j,k in enumerate(c.ARMS):
                history.append(dict(arm=k,index=i,events=events.copy(),triggered=j==3,
                      action=2 if j else 0,success=False,clean=False,response=60 if j==3 else None))
            _,a,b,y = history[-4:]
            a["events"]["chassis"] = 75
            if i!=1:
                b["events"]["chassis"] = 83
            if i==2:
                y["response"]=78
            if i==3:
                y["events"]["chassis"]=87
            if i==4:
                b["events"]["chassis"]=None
                y["events"]["chassis"]=99
                y["events"]["tipped"]=101
        with patch.object(c,"REPEATS",5):
            result = c.summarize(history)
        x=result["paired"]["chassis"]
        self.assertEqual(x["absent_after_response"],[0])
        self.assertEqual(x["added_vs_either"],[4])
        self.assertEqual(x["ref_disagreement"],[1,4])
        self.assertTrue(result["trip"])
