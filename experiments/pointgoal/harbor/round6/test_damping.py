"""Round 6 v1.0. Run with the TacDex project on PYTHONPATH."""

import argparse
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import torch

import damping


ARCHIVE = None


class DampingTests(unittest.TestCase):
    def test_direction_and_heading_compensation(self):
        observer = SimpleNamespace(yaw=torch.zeros(2))
        shape = torch.zeros(2, 66)
        shape[:, 34] = -1
        first = damping.estimate_drive_correction(observer, shape)
        torch.testing.assert_close(first, torch.zeros(2))
        # Both boxes move +10 cm/s along world -Y. The second chassis turns +90°
        # in place; world -Y points sideways to it and needs no drive correction.
        shape[0, 1] = -0.002
        observer.yaw[1] = torch.pi / 2
        shape[1, 33:35] = torch.tensor([-1.0, 0.0])
        shape[1, 0] = -0.002
        observed = damping.estimate_drive_correction(observer, shape)
        torch.testing.assert_close(observed, torch.tensor([-0.5 * 0.10 / 0.35, 0.0]),
                                   atol=1e-5, rtol=1e-5)

    def test_gating_saturation_and_ppo_minibatches(self):
        action = torch.zeros(5, 14)
        action[:, 12] = 0.2
        trim = torch.zeros(5, 32)
        trim[:, 9] = torch.tensor([0.0, 1.0, 1.0, 1.0, 0.5])
        trim[:, 25] = torch.tensor([0.0, 0.07, 0.01, 0.04, 0.01])
        trim[:, 31] = -0.30
        trim[2, 31] = 1.00
        expected = torch.tensor([0.2, 0.0, 0.35, -0.15, -0.05])
        drive = damping.terminal_drive(action, trim, trim[:, 31])
        torch.testing.assert_close(drive, expected)
        idx = torch.tensor([4, 1, 3])
        torch.testing.assert_close(damping.terminal_drive(action[idx], trim[idx], trim[idx, 31]), drive[idx])

    def test_archived_cloud_observer_and_reset(self):
        if ARCHIVE is None:
            self.skipTest("Pass --archive <round4-grip-26491/frozen> to check source trajectories")
        from tacdex.cartesian import CartesianObservation
        from tacdex.cloud import encode_pair
        from tacdex.deployment import ARMOR_ALIGNMENT, ARMOR_TRAIN_POSE, CARRY_PROFILE
        from tacdex.model import build_model

        damping.install()
        damping.install()
        model, _ = build_model()
        home = torch.zeros(12)
        observer = CartesianObservation(2, "cpu", model, home, home.new_tensor(model.actuator_ctrlrange[2:]))
        observer.use_grasp_profile(CARRY_PROFILE)
        observer.use_armor(ARMOR_TRAIN_POSE + ARMOR_ALIGNMENT)
        prop = torch.zeros(2, 47)
        prop[:, 32] = 1
        for split, case, first_sample in (("fixed", 14, 865), ("unseen", 47, 724)):
            base = ARCHIVE / "slow" / split
            with np.load(base / "replay.npz") as f:
                poses = f["box_pose_50hz"][:, case]
                template = f["scoring_points"][case]
                goal_cloud = f["scoring_goal"][case]
                start, goal = f["start"][case], f["goal"][case]
            axis = goal[:2] - start[:2]
            axis = axis / np.linalg.norm(axis)
            observer.reset(torch.arange(2))

            def observe_at(xyz, rot):
                observed = torch.tensor(template @ rot.T + xyz).expand(2, -1, -1)
                target = torch.tensor(goal_cloud).expand_as(observed)
                features, _, _ = observer.observe(encode_pair(observed, target, 0.05), prop)
                self.assertEqual(observer.armor_trim.shape, (2, 32))
                measured = features[0, :2] - features[0, 33:35]
                np.testing.assert_allclose(measured.numpy(), xyz[:2] - goal[:2], atol=2e-4)
                return observer.armor_trim[:, -1].clone()

            # The production point-cloud encoder and Cartesian observer see the
            # archived boxes. Poses are used only to generate sensor inputs and an
            # independent velocity reference; the controller receives no truth.
            torch.testing.assert_close(observe_at(start, poses[0, 3:].reshape(3, 3)), torch.zeros(2))
            for k in (first_sample, first_sample + 1):
                correction = observe_at(poses[k, :3], poses[k, 3:].reshape(3, 3))
            speed = np.dot(poses[k, :2] - poses[k - 1, :2], axis) / 0.02
            expected = 0.5 * speed * axis[1] / 0.35
            self.assertAlmostEqual(correction[0].item(), expected, delta=0.003)
            observer.reset(torch.tensor([0]))
            k += 1
            correction = observe_at(poses[k, :3], poses[k, 3:].reshape(3, 3))
            self.assertEqual(correction[0].item(), 0)
            speed = np.dot(poses[k, :2] - poses[k - 1, :2], axis) / 0.02
            self.assertAlmostEqual(correction[1].item(), 0.5 * speed * axis[1] / 0.35, delta=0.003)
            observer.new_target(torch.tensor([1]))
            k += 1
            correction = observe_at(poses[k, :3], poses[k, 3:].reshape(3, 3))
            self.assertEqual(correction[1].item(), 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--archive", type=Path)
    args, remaining = parser.parse_known_args()
    ARCHIVE = args.archive
    torch.set_num_threads(1)
    unittest.main(argv=[__file__, *remaining])
