"""CPU trajectory accounting for the sensor-only handoff."""
import unittest

import numpy as np

from . import student_turn as stage


class TestStudentTurn(unittest.TestCase):
    def test_matching(self):
        self.assertEqual(stage.lane_plan(2,4).tolist(),[0,0,0,0,1,1,1,1])
        for dims in [(0,4),(129,4),(8,3)]:
            with self.assertRaises(ValueError):
                stage.lane_plan(*dims)

    def test_support_is_post_action_and_not_post_terminal(self):
        view=dict(branch_frame=np.array([4,6,7,8]),steps=np.array([20,16,15,50]),
                  armor_impulse_Ns=np.zeros((50,4,6,2)),height_m=np.full((50,4),.18))
        view["armor_impulse_Ns"][13,0,:2]=1.
        view["armor_impulse_Ns"][17,3,:2]=1.
        view["armor_impulse_Ns"][17,3,0,1]=-1.
        view["armor_impulse_Ns"][15,1,:2]=1.
        stats=stage.support(view,np.arange(4),[dict(success=i==1) for i in range(4)],10)
        self.assertEqual(stats,dict(active=2,supported=1,dual=2,ended_success=1,ended_failure=1))

    def test_repeated_source_rejected(self):
        view=dict(source=np.array([1,2,1,2]))
        with self.assertRaises(ValueError):
            stage.summary(view,[{}]*4,2,0)


if __name__=="__main__":
    unittest.main()
