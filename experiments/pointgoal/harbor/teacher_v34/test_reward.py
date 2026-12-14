"""3.4.1 deterministic terminal and contact checks."""
import unittest
import tempfile
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from .experiment import score
from . import night


def example():
    n = 60
    pose = np.zeros((n, 1, 12))
    pose[:, 0, 3:] = np.eye(3).flatten()
    pose[10:, 0, 0] = 1
    zero = np.zeros((n, 1))
    impulse = np.zeros((n, 1, 9, 2))
    impulse[:, :, :2] = .01
    return dict(initial_error_m=[1.], initial_pose=pose[0], goal=np.array([[1.,0,0]]),
                rotation=np.eye(3)[None], start=np.zeros((1,3)), box_pose_50hz=pose,
                height_m=zero+.1, error_m=1-pose[:,:,0], armor_impulse_Ns=impulse,
                dropped=zero.copy(), tipped=zero, chassis_hit_50hz=zero, wrist_end_N=zero,
                steps=[n], first_end=[11], speeds=np.zeros((n,1,4)), fresh=zero.astype(bool),
                forearm_N=np.zeros((n,1,2)), changed=zero)


class TestReward(unittest.TestCase):
    def test_first_is_not_stop(self):
        d = example()
        self.assertTrue(score(d)[0]["settled"])
        for key in ("speeds", "dropped", "error_m", "armor_impulse_Ns"):
            d = example()
            d[key][-25] = 0 if key == "armor_impulse_Ns" else 1
            row = score(d)[0]
            self.assertTrue(row["clean"])
            self.assertFalse(row["settled"])

    def test_pressure(self):
        d = example()
        original = score(d)[0]
        d["forearm_N"][:] = 100
        d["fresh"][2] = True
        result = score(d)[0]
        self.assertEqual(result["dual"], 1)
        self.assertEqual(result["reward"], original["reward"])

    def test_short_window(self):
        d = example()
        d["steps"] = [34]
        self.assertFalse(score(d)[0]["settled"])

    def test_suffix(self):
        d = example()
        d["speeds"][-4] = 1
        self.assertEqual(score(d)[0]["quiet_ticks"], 3)

    def test_search(self):
        def fake(env, actor, seed, brake, arm, path, deadline):
            row = score(example())[0]
            return [dict(row, reward=brake, intervention=int(brake>0), settled=brake>0)]
        with tempfile.TemporaryDirectory(dir=".") as tmp, patch.object(
                night.panel, "_model", return_value=(None,None)), patch.object(night, "rollout", fake):
            root = Path(tmp)/"mock"
            night.run(root, 8)
            result = json.loads((root/"summary.json").read_text())
            self.assertEqual(result["candidate_for_review"], [.1,0])
            self.assertEqual(len(result["stages"]), 54)

    def test_regression(self):
        row = score(example())[0]
        alt = dict(row, settled=False, wrist=True)
        issues = night.regressions({night.F:[row], "alt":[alt]}, "alt", 123)
        self.assertEqual(issues[0]["reasons"], ["wrist","settled"])


if __name__ == "__main__":
    unittest.main()
