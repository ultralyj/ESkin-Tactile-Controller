"""PointGoal v2.0 CPU contracts. The physics stub tests transitions, not contact dynamics."""

import io
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from tacdex.cloud import encode_pair
from tacdex.model import DIMENSIONS
from tacdex.objects import support_height
from .environment import PointEnv, limit_student_action, make_cases, skin_features
from .evaluation import _angle_deg, evaluate


class Cases(unittest.TestCase):
    def test_balanced_splits_and_geometry(self):
        for kind in ("box", "cylinder"):
            cases, tasks = make_cases(96, 77, kind, "test", "cpu")
            size, start, yaw, goal, rot = cases
            self.assertEqual([tasks.count(t) for t in ("Lift", "Air", "Ground")], [32] * 3)
            scales = size / torch.tensor(DIMENSIONS[kind])
            self.assertTrue(((scales >= 0.90) & (scales <= 1.10)).all())
            if kind == "cylinder":
                torch.testing.assert_close(size[:, 0], size[:, 1])
            shift = (goal - start)[:, :2].norm(dim=1).view(-1, 3)
            self.assertTrue((shift[:, 0] <= 0.1).all())
            self.assertTrue(((shift[:, 1:] >= 0.15) & (shift[:, 1:] <= 1.1)).all())
            clearance = (goal[:, 2] - support_height(kind, size, rot)).view(-1, 3)
            self.assertTrue(((clearance[:, :2] >= 0.1) & (clearance[:, :2] <= 0.3)).all())
            self.assertTrue((clearance[:, 2] == 0).all())
            self.assertTrue((rot[2::3, 2, 2] == 1).all())
            self.assertTrue((rot[:, 2, 2] >= math.cos(0.15) ** 2).all())
            goal_yaw = torch.atan2(rot[:, 1, 0], rot[:, 0, 0])
            self.assertTrue(((goal_yaw - yaw).cos() >= 0.5).all())
            repeat, _ = make_cases(96, 77, kind, "test", "cpu")
            dev, _ = make_cases(96, 77, kind, "dev", "cpu")
            for a, b in zip(cases, repeat):
                torch.testing.assert_close(a, b)
            self.assertFalse(torch.equal(start, dev[1]))

    def test_extrapolation_and_swap(self):
        size, *_ = make_cases(48, 7, split="size", device="cpu")[0]
        scales = size / torch.tensor(DIMENSIONS["box"])
        self.assertTrue(((scales < 0.9) | (scales > 1.1)).all())
        cases, tasks = make_cases(24, 7, split="swap", device="cpu")
        for field in cases[:3]:
            torch.testing.assert_close(field, field[::3].repeat_interleave(3, dim=0))
        self.assertEqual(tasks, ["Lift", "Air", "Ground"] * 8)
        self.assertEqual(len(torch.unique(cases[3], dim=0)), 24)

    def test_board_order(self):
        frame = SimpleNamespace(force_N=torch.zeros(2, 672), ready=torch.tensor([False, True]),
                                age_s=torch.tensor([0.02, 0.01]))
        frame.force_N[1, 16:32] = 1.0
        frame.force_N[1, -1] = 2.0
        x = skin_features(frame)
        self.assertEqual(x.shape, (2, 44))
        torch.testing.assert_close(x[1, [1, 41, 42, 43]],
                                   torch.tensor([math.log(17), math.log(3), 1.0, 0.01]))

    def test_student_guard_only_limits_motion(self):
        points = torch.zeros(2, 2, 128, 6)
        points[:, 0, :, 1] = -0.30
        action = torch.ones(2, 14)
        action[1, 12] = -1.0
        limited = limit_student_action(action, points)
        torch.testing.assert_close(limited[:, :12], action[:, :12])
        torch.testing.assert_close(limited[:, 12], torch.tensor([0.0, -1.0]))
        points[:, 1] = torch.randn_like(points[:, 1])
        torch.testing.assert_close(limit_student_action(action, points), limited)
        torch.testing.assert_close(limit_student_action(action * 0, points), action * 0)


class CpuPhysics:
    """No dynamics. Teleport to the goal explicitly to test first hits and resets."""

    def __init__(self, n, device, *, monitor_contacts, sensors, **kwargs):
        assert device == "cpu" and sensors and monitor_contacts
        self.host = SimpleNamespace(names=b"stub", body=lambda _: SimpleNamespace(id=2))
        self.arm_q = self.arm_v = list(range(6, 18))
        self.base, self.box = 0, 1
        self.q, self.v = torch.zeros(n, 25), torch.zeros(n, 24)
        self.pos = torch.zeros(n, 3, 3)
        self.rot = torch.eye(3).repeat(n, 3, 1, 1)
        self.ctrl, self.targets = torch.zeros(n, 14), torch.zeros(n, 12)
        self.limits = torch.tensor([[-3., 3.]]).repeat(12, 1)
        self.history_t = torch.zeros(n, dtype=torch.long)
        self.armor = SimpleNamespace(tensor=torch.zeros(n, 9, 2), arm_roles=None)
        self.grasp = SimpleNamespace(hit_t=torch.zeros(n), coverage=lambda _: torch.zeros(n))
        self.skin = SimpleNamespace(read=lambda: SimpleNamespace(
            force_N=torch.zeros(n, 672), ready=torch.zeros(n, dtype=torch.bool), age_s=torch.zeros(n)))

    def reset(self, ids):
        self.rot[ids, self.box] = torch.eye(3)

    def refresh(self):
        self.pos[:, self.box] = self.q[:, -7:-4]

    def resize(self, *args):
        pass

    def command(self, *args):
        pass

    def advance(self):
        pass


class Transitions(unittest.TestCase):
    def test_angles(self):
        identity = np.eye(3)
        for kind in ("box", "cylinder"):
            self.assertEqual(_angle_deg(np.diag([1, -1, -1]), identity, kind), 0)
        quarter = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        self.assertEqual(_angle_deg(quarter, identity, "cylinder"), 0)
        self.assertEqual(_angle_deg(quarter, identity, "box"), 90)

    @patch("tacdex.env.Physics", CpuPhysics)
    def test_wrong_goal_only_changes_observation(self):
        env = PointEnv(24, 3, {"env": {}}, role="student", training=False, device="cpu")
        inputs = []

        class Probe(torch.nn.Module):
            def forward(self, obs):
                inputs.append(obs["cloud"].clone())
                # Reach the original first goal at t=1, then leave and collide.
                if len(inputs) == 1:
                    env.p.pos[0, env.p.box] = env.goal[0]
                    env.p.rot[0, env.p.box] = env.goal_rot[0]
                else:
                    env.p.pos[0, env.p.box] = 10
                    env.p.grasp.hit_t[0] = 1
                return torch.zeros(24, 14)

        actor = Probe()
        clean = evaluate(env, actor, "swap", steps=2)
        right = inputs[0]
        inputs.clear()
        env.p.grasp.hit_t.zero_()
        stream = io.BytesIO()
        with patch("pathlib.Path.open", return_value=stream), patch.object(stream, "close"):
            wrong = evaluate(env, actor, "wrong", replay="stub.npz", steps=2)
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as data:
            self.assertEqual(data["steps"][0], 1)
            self.assertEqual(data["successes"].tolist(), [0])
            np.testing.assert_equal(data["box_pose_50hz"][0, 0], data["box_pose_50hz"][1, 0])
            np.testing.assert_equal(data["shown_target_world"], data["target_world"][data["shown_case"]])
        self.assertEqual(clean, wrong)
        self.assertFalse(wrong[0]["chassis"])
        self.assertEqual(wrong[0]["first_s"], 0.02)
        indices = torch.arange(24).reshape(-1, 3).roll(-1, dims=1).flatten()
        expected = encode_pair(right[:, 0, :, :3], right[indices, 1, :, :3])
        torch.testing.assert_close(inputs[0], expected)

    @patch("tacdex.env.Physics", CpuPhysics)
    def test_student_first_hit(self):
        for training in (False, True):
            env = PointEnv(3, 21, {"env": {}}, role="student", training=training, device="cpu")
            self.assertIsNone(env.feedback)
            obs = env.get_observations()
            self.assertEqual(set(obs.keys()), {"cloud", "proprio", "skin"})
            self.assertEqual(obs["proprio"].shape, (3, 47))
            self.assertEqual(obs["cloud"].shape, (3, 2, 128, 6))
            env.p.pos[0, env.p.box] = env.goal[0]
            env.p.rot[0, env.p.box] = env.goal_rot[0]
            env.p.grasp.hit_t[0] = 1
            env.p.armor.tensor[0, 5, 0] = 0.05
            env.episode_length_buf[1] = env.max_episode_length - 1
            env.p.rot[2, env.p.base, 2, 2] = 0.0
            _, reward, done, extra = env.step(torch.zeros(3, 14))
            self.assertTrue(done.all())
            self.assertEqual(extra["time_outs"].tolist(), [False, True, False])
            self.assertEqual(extra["metrics"]["success"].tolist(), [True, False, False])
            self.assertEqual(extra["metrics"]["tipped"].tolist(), [False, False, True])
            self.assertTrue(torch.isfinite(reward).all())
            self.assertEqual(env.episode_length_buf[0].item(), 0 if training else 1)
            self.assertEqual(env.reached[0].item(), not training)


if __name__ == "__main__":
    unittest.main()
