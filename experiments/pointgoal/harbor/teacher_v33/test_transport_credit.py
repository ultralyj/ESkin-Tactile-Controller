"""A job can improve a raw count without earning matched intervention credit."""
from copy import deepcopy
import unittest

import numpy as np

from . import transport_credit as credit


def example():
    n = 280
    a = dict(task=np.array(["Air"]),goal=np.array([[1.,0.,0.]]),start=np.zeros((1,3)),
             steps=np.array([n]),sensed=np.zeros((n,1,7)),height_pts=np.ones((n,1,2)))
    a.update({k:np.zeros((n,1)) for k in credit.FIELDS})
    a["qpos"] = np.zeros((n,1,7))
    a["box_pose_50hz"] = np.zeros((n,1,12))
    a["applied_action_50hz"] = np.zeros((n,1,14))
    a["armor_impulse_Ns"] = np.ones((n,1,9,2))
    a["height_m"][:] = .12
    b = deepcopy(a)
    b["applied_action_50hz"][225:,0,12] = .04
    b["qpos"][227:,0,0] = .1
    b["box_pose_50hz"][230:,0,0] = .7
    t = dict(trigger=[80],bad=[-1],support=[200])
    return a,b,t,deepcopy(t)


class Attribution(unittest.TestCase):
    def test_move_then_progress(self):
        r = credit.certify(*example(),0)
        self.assertEqual((r["delta"],r["separation"],r["half"]),(225,227,230))
        self.assertTrue(r["earned"])

    def test_not_earned_after_drop_or_before_motion(self):
        a,b,t,q = example()
        q["bad"] = [229]
        self.assertFalse(credit.certify(a,b,t,q,0)["earned"])
        q["bad"] = [-1]
        b["qpos"][227:240,0,0] = 0.
        self.assertFalse(credit.certify(a,b,t,q,0)["earned"])

    def test_disagreement_before_wheels(self):
        a,b,t,q = example()
        b["sensed"][225,0,3] = .05
        self.assertFalse(credit.certify(a,b,t,q,0)["common"])
        b["sensed"][:] = 0.
        b["applied_action_50hz"][225,0,3] = .05
        self.assertFalse(credit.certify(a,b,t,q,0)["common"])

    def test_progress_already_present(self):
        a,b,t,q = example()
        a["box_pose_50hz"][246:,0,0] = .6
        self.assertFalse(credit.certify(a,b,t,q,0)["earned"])


if __name__=="__main__":
    unittest.main()
