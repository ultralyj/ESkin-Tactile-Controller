"""Frozen height-conditioned v1.2 teacher for ground-level rigid boxes."""
import json

import numpy as np

from aligned_approach import aligned_approach
from level_motion import HoldEnv, Settings, episode
from place import ROOT

DIRECTORY = ROOT / "results/v1.2"


class AlignedBoxEnv(HoldEnv):
    def approach_stationary(self, front_distance, stop_tolerance, hook):
        # When already on the zero-yaw approach axis, retain the direct drive.
        if abs(self.relative_box()[0]) <= .001:
            return super().approach_stationary(front_distance, stop_tolerance, hook)
        return aligned_approach(self, front_distance, stop_tolerance, hook)


def replay(dx, dy, height, *, trace=None, display=None):
    policy = json.loads((DIRECTORY / "policy.json").read_text(encoding="utf8"))
    key = "short" if height < policy["switch_height_m"] else "standard"
    profile = policy[key]
    with np.load(DIRECTORY / profile["trajectory"], allow_pickle=False) as saved:
        result = episode(saved["commands"], (dx, dy, 0.), size=(.40, .50, height),
                         settings=Settings(**profile["grasp"]), env_factory=AlignedBoxEnv,
                         trace=trace, display=display)
    result["profile_height_m"] = profile["height_m"]
    return result
