"""v3.4.1-A1. Checks for audit-only attribution and skin sampling."""
import unittest

from .audit_night import compare, eligible, RISKS
from .skin_windows import exposure_ticks


def run_row(**fields):
    r = dict(case=0, clean=False, settled=False, first=False, intervention=0,
             reward=0, **dict.fromkeys(RISKS,False))
    r.update(fields)
    return [r]


def aux(early=False):
    return [dict(case=0,before_hit=early,before_hold=early,extended=True)]


class TestAudit(unittest.TestCase):
    def test_two_controls(self):
        trial = run_row(first=True,clean=True,settled=True,intervention=1,wrist=True)
        a = run_row(wrist=True)
        b = run_row(first=True,clean=True)
        c = compare(a,b,trial,aux(True))
        self.assertEqual(c["counts"]["F_disagree_clean"],1)
        self.assertEqual(c["cases"]["changed_gain_settled"],[0])
        self.assertNotIn("changed_gain_clean",c["cases"])
        self.assertIn("worse_vs_either_wrist",c["cases"])
        self.assertNotIn("worse_vs_both_wrist",c["cases"])

    def test_late_commands_do_not_earn_gain(self):
        trial = run_row(first=True,clean=True,settled=True,intervention=11)
        c = compare(run_row(),run_row(),trial,aux(False))
        self.assertEqual(c["cases"]["gain_vs_both_settled"],[0])
        self.assertNotIn("changed_gain_settled",c["cases"])

    def test_strict_gate(self):
        a = run_row()[0]
        b = run_row(reward=.1,intervention=1)[0]
        self.assertEqual(eligible(b,a),[])
        b["chassis"] = True
        self.assertEqual(eligible(b,a),["chassis"])
        b["reward"] = 0.
        self.assertIn("reward",eligible(b,a))

    def test_skin(self):
        self.assertEqual(exposure_ticks(3),[1,2])
        self.assertEqual(exposure_ticks(5),[3,4,5])
        self.assertEqual(exposure_ticks(745),[743,744,745])
        times = [t for t in range(1,1001) if t*10//25>(t-1)*10//25]
        self.assertEqual(len(times),400)
        self.assertEqual([j for t in times for j in exposure_ticks(t)],list(range(1,1001)))


if __name__ == "__main__":
    unittest.main()
