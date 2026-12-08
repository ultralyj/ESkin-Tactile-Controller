"""Replay the offline IK path for the two skin-covered forearms (joints 1–4)."""
import json
from pathlib import Path

import numpy as np


def trajectory():
    policy = json.loads(Path(__file__).with_name("policy.json").read_text(encoding="utf-8"))
    opened, closed, lift, curl = (np.array(policy[name]) for name in ("open", "closed", "lift", "curl"))
    returning = curl[policy["return_index"]:][::-1]
    phases = ("settle", "grasp", "lift", "tip", "hold", "return", "return")
    paths = ([opened, opened], [opened, closed], lift, curl, [curl[-1], curl[-1]],
             returning, [returning[-1], returning[-1]])
    return policy["control_dt_s"], zip(phases, policy["durations_s"], paths)


def blend(poses, fraction):
    u = fraction * fraction * (3 - 2 * fraction) * (len(poses) - 1)
    index = min(int(u), len(poses) - 2)
    return poses[index] + (u - index) * (poses[index + 1] - poses[index])
