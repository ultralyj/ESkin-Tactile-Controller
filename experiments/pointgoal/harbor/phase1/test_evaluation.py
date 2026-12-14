"""Phase 1 v1.0. CPU checks for development scoring and restartable evidence."""

from pathlib import Path
from uuid import uuid4
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from phase1.evaluation import GROUPS, _cached, _finish, _score, development_cases


def synthetic_carry():
    n = 40
    pose = np.zeros((n, 1, 12))
    pose[:, 0, 3:] = np.eye(3).reshape(1, 9)
    pose[:, 0, 2] = 0.40
    pose[:3, 0, 2] = 0.30
    pose[4:16, 0, 0] = np.arange(1, 13) / 12
    pose[16:, 0, 0] = 1
    loads = np.zeros((n, 1, len(GROUPS), 2))
    loads[3:, :, :2, :] = 0.10
    loads[:3, :, -1, 0] = 0.20
    goal = pose[-1, :, :3].copy()
    return dict(
        steps=np.array([n]), box_pose_50hz=pose, height_m=pose[:, :, 2] - 0.30,
        load_groups=np.asarray(GROUPS), chassis_hit_50hz=np.zeros((n, 1), bool),
        armor_impulse_Ns=loads, arm_contact_50hz=np.ones((n, 1, 2), bool),
        armor_area_cm2=np.ones((n, 1)), bilateral_area_cm2_50hz=np.ones((n, 1)),
        tipped=np.zeros((n, 1), bool), dropped=np.zeros((n, 1), bool),
        size=np.array([[0.40, 0.50, 0.60]]), box_weight_N=np.array([10.0]),
        start=pose[0, :, :3], goal=goal, scoring_points=np.zeros((1, 128, 3)),
        scoring_goal=np.broadcast_to(goal[:, None], (1, 128, 3)),
        error_m=np.linalg.norm(pose[:, :, :3] - goal, axis=-1),
    )


class TestEvaluation(unittest.TestCase):
    def test_split(self):
        env = SimpleNamespace(device="cpu")
        (size, start, _, goal, _), tasks = development_cases(env, False)
        self.assertEqual(tasks.count("Carry"), 128)
        self.assertEqual(tasks.count("Lift"), 16)
        self.assertEqual(tasks.count("Short"), 16)
        self.assertEqual(torch.unique(start, dim=0).shape[0], 160)
        delta = (goal[:, :2] - start[:, :2]).norm(dim=1)
        self.assertTrue(((delta[:128] >= 0.70) & (delta[:128] <= 1.10)).all())
        self.assertTrue((delta[128:144] == 0).all())
        torch.testing.assert_close(delta[144:], torch.full((16,), 0.30))
        torch.testing.assert_close(goal[128:, 2] - size[128:, 2] / 2, torch.full((32,), 0.10))
        small, tasks = development_cases(env, True)
        self.assertEqual(len(tasks), 8)
        torch.testing.assert_close(small[1][:6], start[:6])

    def test_first_try(self):
        for event in ("floor_recontact", "dropped", "regrasp"):
            data = synthetic_carry()
            if event == "floor_recontact":
                data["armor_impulse_Ns"][11, :, -1, 0] = 0.05
            elif event == "regrasp":
                data["armor_impulse_Ns"][4:9, :, 0, 0] = 0
            else:
                data["dropped"][-1] = True
            row = _score(data, ["Carry"])[0]
            self.assertTrue(row[event])
            self.assertFalse(row["first_try"])
            if event != "regrasp":
                self.assertTrue(row["armor_carry"])

    def test_episode_truncation(self):
        data = synthetic_carry()
        data["steps"][0] -= 1
        data["dropped"][-1] = True
        row = _score(data, ["Carry"])[0]
        self.assertFalse(row["dropped"])
        self.assertFalse(row["armor_carry"])
        self.assertEqual(row["longest_hold_frames"], 24)

    def test_independent_audit_and_cache(self):
        folder = Path.cwd() / f"phase1-audit-test-{uuid4().hex}"
        folder.mkdir()
        try:
            key = dict(step=0, group="D")
            counts = _finish(folder, synthetic_carry(), ["Carry"], key)
            for name in ("armor_carry", "armor_transport", "first_try", "count"):
                self.assertEqual(counts[name], 1)
            self.assertEqual(_cached(folder, key), counts)
            self.assertIsNone(_cached(folder, dict(step=250, group="D")))
            (folder / "audit.json").write_text("{}", encoding="utf-8")
            self.assertIsNone(_cached(folder, key))
        finally:
            for path in folder.iterdir():
                path.unlink()
            folder.rmdir()


if __name__ == "__main__":
    unittest.main()
