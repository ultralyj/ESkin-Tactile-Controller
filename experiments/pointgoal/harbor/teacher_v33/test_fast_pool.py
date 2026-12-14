"""Direct turn sampling, source independence and permission boundaries."""
from copy import deepcopy
import unittest

from . import fast_gate as gate, fast_pool as pool


def trial(**extra):
    row=dict(action=2,actual=True,base_hit=False,control=False,outcome=True,hit=True,win=True,
             reference=False,sham=False,lost=False,brake=None,repeat_loss=False,
             new_events=[],repeat_events=[],original_events=[],presented=True)
    row.update(extra)
    return row


def example(k,n):
    return dict(source=k,index=k,trials=[trial() for i in range(n)])


def history():
    return [dict(source=k,success=False,clean_carry=False) for k in range(6)]


class FastSampleTests(unittest.TestCase):
    def test_separate_benchmark(self):
        self.assertEqual(pool.role("speed01"),"benchmark_only")
        self.assertEqual(pool.role(gate.JOB),"verification")
        self.assertNotIn("speed01",pool.TRAIN)
        self.assertNotIn(gate.JOB,pool.TRAIN)
        self.assertEqual(len({pool.JOBS[k][0] for k in pool.JOBS}),len(pool.JOBS))
        with self.assertRaises(ValueError):
            pool.role("unregistered")
        with self.assertRaises(ValueError):
            gate.inspect(None,"speed01",False)

    def test_screen_does_not_use_validation_outcome(self):
        first=[example(1,2),example(2,2)]
        base=history()
        base[1]["success"]=True
        self.assertEqual(pool.sources(first,base,True),[1,2])
        self.assertEqual(pool.sources(first,base,False),[2])
        first[1]["trials"][0]["repeat_loss"]=True
        self.assertEqual(pool.sources(first,base,True),[1])

    def test_eight_response_quality(self):
        base=history()
        row=example(3,8)
        self.assertTrue(pool.confirmed(row,8))
        row["trials"][:2]=[trial(win=False,outcome=False,hit=False)]*2
        self.assertTrue(pool.good_train(row,base))
        self.assertFalse(pool.confirmed(row,8))
        for key in ("sham","base_hit","control","repeat_loss","lost","new_events","original_events"):
            z=deepcopy(row)
            z["trials"][0][key]=True
            self.assertFalse(pool.good_train(z,base))
        z=deepcopy(row)
        z["trials"][3]["actual"]=False
        self.assertFalse(pool.good_train(z,base))
        row["trials"][3]=trial(win=False,outcome=False,hit=False)
        self.assertFalse(pool.good_train(row,base))

    def test_no_unconfirmed_gain(self):
        base=history()
        rows=[example(k,2) for k in range(4)]
        picks=list(range(4))
        doc=pool.confirm_report(rows,base,picks)
        self.assertTrue(doc["passed"])
        self.assertEqual(doc["clean"],[[0,4],[0,4]])
        for key in ("repeat_loss","sham","original_events","new_events","lost"):
            r=deepcopy(rows)
            r[0]["trials"][1][key]=True
            self.assertFalse(pool.confirm_report(r,base,picks)["passed"])
        base[1]["success"]=True
        self.assertFalse(pool.confirm_report(rows,base,picks)["passed"])
        with self.assertRaises(ValueError):
            pool.confirm_report(rows[::-1],base,picks)

    def test_training_anchors_and_losses_preserved(self):
        row=example(2,2)
        base=history()[2]
        first=gate.label(row,base,[],True)
        self.assertEqual([v for i,v in enumerate(first) if i in (1,6,10)],[1,0,0])
        bad=trial(sham=True,repeat_loss=True)
        rejected=gate.label(row,base,[bad],False)
        self.assertEqual([v for i,v in enumerate(rejected) if i in (1,6,10)],[0,1,1])
        with self.assertRaises(ValueError):
            gate.label(row,base,[bad],True)
        self.assertEqual(pool.new_tips([example(0,2),dict(source=4,trials=[
            trial(original_events=["tipped"])])]),[4])


if __name__=="__main__":
    unittest.main()
