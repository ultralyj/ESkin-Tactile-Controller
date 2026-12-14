import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from . import more_points as study


class TestFresh(unittest.TestCase):
    def test_final_assembly_uses_same_brake_contract(self):
        default = study.panel._audit
        def check(path,trace,static,src,age):
            self.assertIs(study.panel._audit,study.brake.audit)
            self.assertEqual(len(src),512)
            self.assertFalse(age.any())
            return "checked"
        with patch.object(study.panel,"_score_save",check):
            self.assertEqual(study.assembled_scores(Path("."),{},{}),"checked")
        self.assertIs(study.panel._audit,default)

    def test_recovery_keeps_first_stream(self):
        self.assertNotIn("full01",study.JOBS)
        self.assertEqual(study.JOBS["full01b"],("more01",8260401))
        self.assertEqual([v[0] for v in study.JOBS.values()],list(study.fast_pool.TRAIN))

    def fixtures(self):
        ground = dict(q=np.arange(24).reshape(6,4))
        matched = dict(q=np.repeat(ground["q"][:,[3,1]],3,axis=1))
        matched["q"][2:,2] = -1
        matched["q"][3:,5] = -2
        obs = torch.arange(12).reshape(6,2,1)
        later = torch.full((6,2,1),-1)
        later[0,0] = obs[2,1]
        later[0,1] = obs[3,0]
        return ground,matched,obs,later,[1,3],[3,1],[2,3]

    def test_join(self):
        items = self.fixtures()
        expected = items[0]["q"].copy()
        obs = items[2].clone()
        study.merge(*items)
        expected[2:,3] = -1
        expected[3:,1] = -2
        np.testing.assert_array_equal(items[0]["q"],expected)
        obs[3:,1] = -1
        obs[4:,0] = -1
        self.assertTrue(torch.equal(obs,items[2]))

    def test_no_sensor_jump(self):
        items = self.fixtures()
        items[3][0,0] += 1
        with self.assertRaises(ValueError):
            study.merge(*items)
        items = self.fixtures()
        items[1]["q"][0,2] += 1
        with self.assertRaises(ValueError):
            study.merge(*items)

    def test_conservative(self):
        plan = dict(columns=[0,1,2,3,4],admitted=[1,3,4])
        scores = [dict(clean_carry=k in (0,1,3,4)) for k in range(5)]
        proof = [dict(source=1,gain=False,disagreement=[]),dict(source=4,gain=True,disagreement=[])]
        accepted,bad = study.approved(plan,proof,scores,scores)
        self.assertEqual(accepted,[0,4])
        self.assertEqual([r["source"] for r in bad],[1,2,3])
        proof[1]["disagreement"] = ["dropped"]
        self.assertEqual(study.approved(plan,proof,scores,scores)[0],[0])
        with self.assertRaises(ValueError):
            study.approved(plan,proof+proof,scores,scores)


if __name__=="__main__":
    unittest.main()
