"""Round 6 v1.1. Terminal-frame masks and same-noise actuator counterfactuals."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

import damping
from exposure import Exposure, FrameCounts


class ExposureTests(unittest.TestCase):
    def test_terminal_frames_resets_and_grouped_evaluation(self):
        flags = torch.tensor([True, True])
        none = torch.zeros_like(flags)
        first_done = torch.tensor([True, False])
        for resets in (True, False):
            counts = FrameCounts(flags)
            counts.add(flags, flags, flags, first_done, resets)
            counts.add(flags, flags, flags, none, resets)
            counts.add(flags, flags, flags, flags, resets)
            data = counts.summary()
            self.assertEqual(data["frames"], 6 if resets else 4)
            self.assertEqual(data["episodes"], 3 if resets else 2)
            self.assertEqual(data["episodes_effective"], data["episodes"])
            self.assertEqual(data["mean_first_effective_s"], 0.02)
            self.assertEqual(data["effective_frames"], data["frames"])
            if not resets:
                monitor = Exposure("damped")
                monitor.counts, monitor.steps = counts, 3
                cases = [dict(case=0, task="Lift", seconds=.02), dict(case=1, task="Carry", seconds=.06)]
                with tempfile.TemporaryDirectory() as tmp:
                    out = Path(tmp) / "exposure.json"
                    report = monitor.write_evaluation(out, cases)
                    self.assertEqual(report["by_task"]["Carry"]["effective_frames"], 3)
                    cases[0]["seconds"] = .06
                    with self.assertRaisesRegex(ValueError, "duration"):
                        monitor.write_evaluation(out, cases)

    def test_rollout_command_probe_uses_actual_gaussian_draw_and_last_clamp(self):
        from tacdex import cartesian
        from tacdex.env import BoxEnv
        from tacdex.model import action_targets
        from tacdex.physics import Physics

        n = 3
        trim = torch.zeros(n, 32)
        trim[:, 9] = 1
        trim[:, 31] = .2
        adjust = torch.zeros(n, 21)
        adjust[:, 5] = 1  # outside footprint protection
        adjust[2, 20] = 1  # carry cap of zero for the last world
        zero = torch.zeros(n, 14)
        physics = Physics.__new__(Physics)
        physics.ctrl, physics.targets = torch.zeros(n, 14), torch.zeros(n, 12)
        physics.limits = torch.tensor([[-1., 1.]] * 12)
        env = BoxEnv.__new__(BoxEnv)
        env.p, env.ready, env.auto_reset = physics, torch.zeros(12), True
        env.get_observations = lambda: {"grasp_adjust": adjust}

        def align(action, kinematics, trim, *args):
            aligned = action.clone()
            aligned[:, 12] = damping.terminal_drive(action, trim, trim[:, 31])
            return aligned

        def step(env, actions):
            actual = cartesian.protect_chassis(actions.clamp(-1, 1), adjust)
            env.p.command(*action_targets(actual, env.ready, env.p.limits))
            return None, None, torch.zeros(n, dtype=torch.bool), {}

        with patch.object(cartesian, "align_with_armor", align), patch.object(BoxEnv, "step", step):
            meter = Exposure("damped")
            meter.install()
            try:
                cartesian.align_with_armor(zero, None, trim)  # an optimization forward
                self.assertEqual(meter.steps, 0)
                with torch.inference_mode():
                    sample = cartesian.protect_chassis(cartesian.align_with_armor(zero, None, trim), adjust)
                    sample[:, 12] += torch.tensor([.05, 1.1, .05])
                    env.step(sample)
                result = meter.counts.summary()
                self.assertEqual(result["frames"], 3)
                self.assertEqual(result["near_and_blended_frames"], 3)
                self.assertEqual(result["protected_drive_changed_frames"], 1)
                self.assertEqual(result["effective_frames"], 1)
                self.assertEqual(meter.counts.counts["effective_frames"].tolist(), [1, 0, 0])
                with tempfile.TemporaryDirectory() as tmp:
                    out = Path(tmp) / "exposure.json"
                    self.assertEqual(meter.write_training(out, 35, 1)["iteration"], 35)
                    with self.assertRaisesRegex(ValueError, "rollout steps"):
                        meter.write_training(out, 35, 2)
            finally:
                meter.uninstall()


if __name__ == "__main__":
    unittest.main()
