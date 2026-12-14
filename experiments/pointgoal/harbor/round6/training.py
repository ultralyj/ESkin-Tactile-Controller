"""Continuous paired PPO with durable milestone checkpoints and runtime receipts."""

import json
import math
import os
from unittest.mock import patch


def train(r4, branch, folder, recipe, first, milestones, *, num_envs=512, on_milestone=None):
    from tacdex import schedule, train as trainer
    from exposure import Exposure

    milestones = tuple(milestones)
    r4.check(branch in ("slow", "damped") and recipe["branch"] == branch, "Wrong PPO branch")
    r4.check(milestones and tuple(sorted(set(milestones))) == milestones
             and milestones[0] > first, "Invalid PPO milestones")
    r4.check(r4.sha(r4.START) == r4.DIGEST, "Starting checkpoint digest mismatch")
    start = r4.load_policy(r4.START)
    r4.check(start["iteration"] == first and start["config"]["seed"] == 42
             and bool(start["algorithm"]["optimizer_state_dict"]["state"]), "Invalid PPO starting state")
    horizon = start["config"]["ppo"]["num_steps_per_env"]
    r4.check(horizon == 24, "Unexpected rollout horizon")
    armor, grasp = r4.profiles(start, "slow")
    updates = milestones[-1] - first
    pinned = folder / "checkpoints"
    pinned.mkdir(parents=True, exist_ok=False)
    writer = trainer.checkpoint_step
    meter = Exposure(branch)

    def save(directory, iteration, state, log_dir):
        # The stock trainer uses a fixed periodic writer with three rolling slots.
        # Pin selected files in a separate directory before subsequent rotation.
        bound_state = dict(state, round6_runtime=recipe)
        rolling = writer(directory.parent / "rolling", iteration, bound_state, log_dir)
        if iteration in milestones:
            checkpoint = pinned / rolling.name
            os.link(rolling, checkpoint)
            loaded = r4.load_policy(checkpoint)
            r4.check(loaded["iteration"] == iteration and loaded["round6_runtime"] == recipe
                     and bool(loaded["algorithm"]["optimizer_state_dict"]["state"])
                     and r4.profiles(loaded, "original") == (armor, grasp),
                     f"Milestone readback failed: {checkpoint}")
            r4.write(checkpoint.with_suffix(".runtime.json"), dict(
                version=recipe["version"], runtime=recipe, iteration=iteration,
                start_sha256=r4.DIGEST, updates=iteration-first, checkpoint_sha256=r4.sha(checkpoint),
                replay="python <job-dir>/experiment.py replay <checkpoint> <split> <new-output-directory>",
            ))
            meter.write_training(folder / f"exposure_{iteration:07d}.json", iteration,
                                 expected_steps=(iteration-first)*horizon)
            if on_milestone is not None:
                on_milestone(iteration, checkpoint)
        return rolling

    # The common divisor preserves the trainer's native writer, W&B slots and
    # retention mechanism even when the requested absolute iterations are uneven.
    interval = math.gcd(*milestones)
    meter.install()
    try:
        with (patch.object(schedule, "SAVE_EVERY", interval),
              patch.object(trainer, "SAVE_EVERY", interval),
              patch.object(trainer, "checkpoint_step", save)):
            trainer.run(num_envs, updates, folder, resume=r4.START,
                        armor_profile=armor, grasp_profile=grasp)
    finally:
        meter.uninstall()

    result = r4.read(folder / "result.json")
    r4.check(result["updates"] == updates and result["iteration"] == milestones[-1]
             and result["num_envs"] == num_envs and not result["overflow"], "PPO run incomplete")
    metrics = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()]
    r4.check([row["iteration"] for row in metrics] == list(range(first+1, milestones[-1]+1))
             and all(row["env_steps"] == row["iteration"]*num_envs*horizon for row in metrics),
             "PPO iteration or environment-step sequence mismatch")
    paths = [pinned / f"iter_{iteration:07d}.pt" for iteration in milestones]
    r4.check(all(path.is_file() and path.with_suffix(".runtime.json").is_file() for path in paths),
             "Missing a requested milestone")
    return paths
