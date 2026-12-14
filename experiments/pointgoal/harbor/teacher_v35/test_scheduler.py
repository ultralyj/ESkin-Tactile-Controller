"""v3.5.5. Offline monitoring and held-out reporting tests. No GPU or run data."""
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from .curriculum import proposal, score
from .results import report
from .watch import write, digest


class Schedule(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_progression(self):
        m = dict(n=512,drop=1,wrist=1,chassis=0,tip=0,regrasp=0,held=251,
                 skin80=1,pooled_skin=.002,static=16,progress=.35,near=14,tail=1)
        for stage in range(1,5):
            name,cfg = proposal(stage,4 if stage==1 else 1,123.,self.root)
            self.assertEqual(len(cfg["parents"]),stage-1)
            self.assertEqual(len(cfg["scale"]),len(cfg["offset"]))
            self.assertEqual(cfg["until"],123.)
            folder = self.root/name
            folder.mkdir()
            write(folder/"setup.json",cfg)
            weight = folder/"step0001.pt"
            weight.write_bytes(b"test")
            write(folder/"verify.json",dict(checkpoints=[dict(step=1,sha=digest(weight))]))
            write(folder/"val0001.json",dict(metrics=m,validation=True,seed=452000,stage=stage))
            write(folder/"finished.json",dict(updates=1))
            self.assertGreater(score(stage,m),score(stage,dict(m,drop=10)))
            self.assertGreater(score(stage,dict(m,skin80=8)),score(stage,m))

    @patch("harbor.teacher_v35.results.audit_exposure")
    def test_partial_and_inconsistent_pools(self, audit):
        modes = ["F","candidate","zero","again"]
        write(self.root/"complete.json",dict(completed=[123],config=dict(modes=modes,heads=[])))
        row = dict.fromkeys("settled clean first loaded chassis wrist tipped dropped landed regrasp acted sensed_actions any_bilateral both samples skin80 joint joint_feedback dual".split(),0)
        row.update(after_lift_actions=0,after_lift_ticks=0)
        for mode in modes:
            rows = [dict(row,case=i) for i in range(128)]
            if mode=="candidate":
                rows[2].update(settled=True,both=8,dual=8,samples=10,skin80=True,joint=True)
            write(self.root/f"123-{mode}.json",dict(rows=rows))
            write(self.root/f"123-{mode}-audit.json",dict(static="match"))
        write(self.root/"124-candidate.json",dict(rows=[]))
        a = report(self.root)
        self.assertEqual(audit.call_count,4)
        self.assertEqual(a["totals"]["candidate"]["joint_rate"],1/128)
        self.assertFalse(a["all_cases_pass"])
        self.assertEqual(a["paired"]["zero_joint_gained"],1)
        write(self.root/"123-zero-audit.json",dict(static="mismatch"))
        with self.assertRaises(ValueError):
            report(self.root)


if __name__=="__main__":
    unittest.main()
