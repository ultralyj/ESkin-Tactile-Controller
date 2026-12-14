"""Round 6 v1.1. Count terminal damping on executed 50 Hz steps."""

import json
from pathlib import Path
from types import SimpleNamespace

import torch

import damping


EPSILON = 1e-6  # normalized forward command
HZ = 50


class FrameCounts:
    """Per-world cumulative counters, including the terminal frame and partial episodes."""

    def __init__(self, prototype):
        zero = torch.zeros_like(prototype, dtype=torch.long)
        self.counts = {key: zero.clone() for key in (
            "frames", "episodes", "ended_episodes", "near_and_blended_frames",
            "protected_drive_changed_frames", "effective_frames", "episodes_near",
            "episodes_effective", "sum_first_effective_frame",
        )}
        self.first_effective_min = torch.full_like(zero, torch.iinfo(torch.long).max)
        self.age = zero.clone()
        self.live = torch.ones_like(prototype, dtype=torch.bool)
        self.had_gate = ~self.live
        self.had_effect = ~self.live

    def add(self, gate, protected, effective, done, auto_reset):
        c, active = self.counts, self.live
        c["episodes"] += active & (self.age == 0)
        self.age += active
        c["frames"] += active
        gate, protected, effective = gate & active, protected & active, effective & active
        c["near_and_blended_frames"] += gate
        c["protected_drive_changed_frames"] += protected
        c["effective_frames"] += effective
        c["episodes_near"] += gate & ~self.had_gate
        first = effective & ~self.had_effect
        c["episodes_effective"] += first
        c["sum_first_effective_frame"] += first * self.age
        self.first_effective_min = torch.where(first, torch.minimum(self.first_effective_min, self.age),
                                               self.first_effective_min)
        self.had_gate |= gate
        self.had_effect |= effective
        ended = active & done.bool()
        c["ended_episodes"] += ended
        if auto_reset:
            self.age.masked_fill_(ended, 0)
            self.had_gate &= ~ended
            self.had_effect &= ~ended
        else:
            self.live &= ~ended

    def summary(self, ids=slice(None)):
        totals = {name: int(x[ids].sum()) for name, x in self.counts.items()}
        effect = totals["episodes_effective"]
        total_frames = totals.pop("sum_first_effective_frame")
        totals["earliest_first_effective_s"] = int(self.first_effective_min[ids].min()) / HZ if effect else None
        totals["mean_first_effective_s"] = total_frames / (effect * HZ) if effect else None
        return totals


class Exposure:
    """Compare the executed sample to zero damping at the same state and Gaussian noise.

    Instantiated in a fresh train/eval worker after controller selection and before
    installing the single-case focus tracer. Only BoxEnv.step commits a frame.
    """

    def __init__(self, branch):
        self.branch = branch
        self.steps = 0
        self.counts = None
        self._patches = []

    def _patch(self, obj, name, replacement):
        self._patches.append((obj, name, getattr(obj, name)))
        setattr(obj, name, replacement)

    def install(self):
        from tacdex import cartesian
        from tacdex.env import BoxEnv
        from tacdex.model import RADIUS, action_targets
        from tacdex.physics import Physics

        if self._patches:
            raise RuntimeError("Exposure already installed")
        align, protect = cartesian.align_with_armor, cartesian.protect_chassis
        step, command = BoxEnv.step, Physics.command
        pending = {}

        def capture_align(action, kinematics, trim, *args):
            aligned = align(action, kinematics, trim, *args)
            # PPO minibatches have gradients enabled; their actor evaluations are not environment steps.
            if torch.is_inference_mode_enabled():
                pending.clear()
                pending["gate"] = (trim[:, 9] > 0) & (
                    trim[:, 25:27].norm(dim=1) < damping.CONFIG["zero_damping_radius_m"])
                if self.branch == "damped":
                    neutral = damping.terminal_drive(action, trim, torch.zeros_like(trim[:, 9]))
                    pending["before_protection"] = aligned[:, 12] - neutral
            return aligned

        def capture_actor_protection(action, adjust):
            actual = protect(action, adjust)
            if "before_protection" in pending:
                alt = action.clone()
                alt[:, 12] -= pending.pop("before_protection")
                pending["mean_delta"] = actual[:, 12] - protect(alt, adjust)[:, 12]
            return actual

        def capture_step(env, actions):
            if "gate" not in pending or pending["gate"].shape != actions[:, 12].shape:
                raise RuntimeError("Missing matching rollout observation")
            gate = pending["gate"]
            changed = effective = torch.zeros_like(gate)
            if self.branch == "damped":
                # The configured Gaussian adds the same exploration draw in both arms.
                # Subtract the difference of protected means *before* clipping the sample.
                alt = actions.clone()
                alt[:, 12] -= pending["mean_delta"]
                adjust = env.get_observations()["grasp_adjust"]
                alt = protect(alt.clamp(-1, 1), adjust)
                pending["neutral_targets"] = action_targets(alt, env.ready, env.p.limits)
            result = step(env, actions)
            if self.branch == "damped":
                changed, effective = pending.pop("applied")
            if self.counts is None:
                self.counts = FrameCounts(gate)
            self.counts.add(gate, changed, effective, result[2], env.auto_reset)
            self.steps += 1
            pending.clear()
            return result

        def capture_command(physics, arm, forward, yaw):
            command(physics, arm, forward, yaw)
            if "neutral_targets" in pending:
                neutral_targets = pending.pop("neutral_targets")
                # Reuse the real wheel-speed limiter on scratch tensors only.
                shadow = SimpleNamespace(targets=torch.empty_like(arm), ctrl=torch.empty_like(physics.ctrl[:, :2]))
                command(shadow, *neutral_targets)
                wheel_delta = physics.ctrl[:, :2] - shadow.ctrl
                effective_delta = (wheel_delta[:, 0] - wheel_delta[:, 1]) * (RADIUS / (2 * 0.35))
                pending["applied"] = ((forward - neutral_targets[1]).abs() > 0.35 * EPSILON,
                                      effective_delta.abs() > EPSILON)

        self._patch(cartesian, "align_with_armor", capture_align)
        self._patch(cartesian, "protect_chassis", capture_actor_protection)
        self._patch(BoxEnv, "step", capture_step)
        self._patch(Physics, "command", capture_command)

    def uninstall(self):
        for obj, name, original in reversed(self._patches):
            setattr(obj, name, original)
        self._patches.clear()

    def _report(self):
        if self.counts is None:
            raise RuntimeError("No executed environment steps")
        return dict(version="1.1", branch=self.branch, hz=HZ, parallel_steps=self.steps,
                    normalized_drive_epsilon=EPSILON,
                    effective_definition="Same sampled noise and state; normalized longitudinal wheel command "
                                         "changed after chassis protection, sample clipping and wheel-speed limiting.",
                    all=self.counts.summary())

    @staticmethod
    def _write(path, report):
        path = Path(path)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(path)
        return report

    def write_training(self, path, iteration, expected_steps=None):
        report = self._report()
        if expected_steps is not None and self.steps != expected_steps:
            raise ValueError(f"Expected {expected_steps} rollout steps, measured {self.steps}")
        if report["all"]["frames"] != self.steps * self.counts.age.numel():
            raise ValueError("Missing training frames")
        report["iteration"] = iteration
        return self._write(path, report)

    def write_evaluation(self, path, cases):
        report = self._report()
        slots = sorted(r["case"] for r in cases)
        if slots != list(range(self.counts.age.numel())):
            raise ValueError("Incomplete evaluation cases")
        report["cases"] = []
        for row in cases:
            i = row["case"]
            data = self.counts.summary(slice(i, i+1))
            if data["frames"] != round(HZ * row["seconds"]):
                raise ValueError(f"Case {i} exposure duration disagrees with its scored duration")
            report["cases"].append(dict(case=i, task=row["task"], **data))
        tasks = sorted({r["task"] for r in cases})
        report["by_task"] = {task: self.counts.summary([r["case"] for r in cases if r["task"] == task])
                             for task in tasks}
        return self._write(path, report)
