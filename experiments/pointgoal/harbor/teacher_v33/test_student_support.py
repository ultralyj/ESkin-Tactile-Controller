import unittest
import numpy as np

from . import student_support as s


def sample():
    n = 60
    z = dict(task=np.array(["Air","Lift"]),steps=np.array([n,n]),
             load_groups=np.array(["left_forearm","right_forearm","left_upper","right_upper","ground"]),
             armor_impulse_Ns=np.zeros((n,2,5,2)),height_m=np.zeros((n,2)))
    for tag in ("dropped","tipped","wrist_end_N","chassis_hit_50hz"):
        z[tag] = np.zeros((n,2))
    z["armor_impulse_Ns"][10:,:,0:2,:] = 1.
    z["height_m"][10:] = .10
    rows = [dict(case=j,task=task,grasp_lifted=True,dropped=False,wrist=False,tipped=False,
            chassis=False,success=False,success_5cm=False,clean_carry=False) for j,task in enumerate(z["task"])]
    return z,rows


class Stable(unittest.TestCase):
    def test_streak_requires_each_tick(self):
        a = np.ones((50,2),dtype=bool)
        a[24:26,0] = False
        start,peak = s.windows(a)
        self.assertEqual(start.tolist(),[-1,24])
        self.assertEqual(peak.tolist(),[24,50])

    def test_earlier_risk_and_late_drop(self):
        z,rows = sample()
        z["wrist_end_N"][4,0] = 3.
        rows[0]["wrist"] = True
        z["dropped"][50,1] = 1.
        rows[1]["dropped"] = True
        r = s.measure(z,rows,[-1,5])
        self.assertEqual(r["cases"]["supported"],[0,1])
        self.assertEqual(r["cases"]["stable"],[1])
        self.assertEqual(r["cases"]["held_clean"],[])
        self.assertEqual(r["ticks"]["stable"],[-1,34])

    def test_early_done_and_ground(self):
        z,rows = sample()
        z["steps"][0] = 34
        z["armor_impulse_Ns"][33,1,4,0] = 1.
        r = s.measure(z,rows,[-1,-1])
        self.assertEqual(r["cases"]["stable"],[])
        self.assertEqual(r["ticks"]["bad"],[-1,33])

    def test_reject_lift_disagreement(self):
        z,rows = sample()
        z["armor_impulse_Ns"][:,:,0,1] = -.1
        with self.assertRaises(ValueError):
            s.measure(z,rows,[-1,-1])


if __name__=="__main__":
    unittest.main()
