"""v3.4.2. Terminal comparison and selection invariants."""
import unittest
import numpy as np

from .arrival_eval import MODES, RISKS, adjudicate, aggregate, choose, end_metrics


def item(hit=False, change=False, **kw):
    return dict(settled=hit, effective_early=change, reward=int(hit)*4,
                **{k:bool(kw.get(k)) for k in RISKS})


def pool(seed,count):
    rows = []
    for i in range(count):
        variants = {k:[item(True,True),item(True,True)] for k in MODES}
        variants["F"] = [item(),item()]
        rows.append(dict(case=i,seed=seed,original=item(),variants=variants))
    return dict(n=128,eligible=count,clean=count,settled=0,skipped={},cases=rows)


class ArrivalTest(unittest.TestCase):
    def test_observed_action_and_both_replicates(self):
        variants = pool(1,1)["cases"][0]["variants"]
        self.assertTrue(adjudicate(item(),variants,"both")["gain"])
        variants["both"][1] = item(True,False)
        self.assertFalse(adjudicate(item(),variants,"both")["gain"])
        variants["both"][1] = item(False,True)
        self.assertTrue(adjudicate(item(),variants,"both")["repeat_disagree"])
        variants["F"][0] = item(True)
        self.assertTrue(adjudicate(item(),variants,"both")["lost"])

    def test_either_reference(self):
        v = pool(1,1)["cases"][0]["variants"]
        v["F"][0] = item(wrist=True)
        v["hold"][0] = item(True,True,wrist=True)
        self.assertEqual(adjudicate(item(wrist=True),v,"hold")["new_risks"],["wrist"])

    def test_sorting(self):
        self.assertIsNone(choose(aggregate([pool(1,6)])))
        a,b = pool(1,2),pool(2,1)
        self.assertEqual(choose(aggregate([a,b])),"stop")
        a["cases"][0]["variants"]["stop"][1] = item(True,True,landed=True)
        self.assertEqual(choose(aggregate([a,b])),"hold")
        b["cases"][0]["variants"]["F"][1] = item(True)
        self.assertIsNone(choose(aggregate([a,b])))

    def test_half_second(self):
        z = np.zeros((77,1))
        impulse = np.zeros((77,1,9,2))
        impulse[:,:,:2] = .1
        data = dict(first_end=[2],steps=[77],armor_impulse_Ns=impulse,
                    height_m=z+.2,speeds=np.zeros((77,1,4)),error_m=z+.01,
                    ctrl=np.zeros((77,1,14)))
        self.assertAlmostEqual(end_metrics(data,0)["first_hold_s"],.48)
        data["speeds"][25,0,2] = .04
        info = end_metrics(data,0)
        self.assertAlmostEqual(info["first_hold_s"],.98)
        self.assertEqual(info["overlap_ticks"],25)


if __name__=="__main__":
    unittest.main()
