"""v2.2.4. Recompute carry rate limits independently from servo commands and contact traces."""
import json
from pathlib import Path
import sys

import numpy as np

from tacdex.model import build_model


def audit(path, limits):
    home = np.array([-.55, -1.3, -1., 0., 0., 0., .55, -1.3, -1., 0., 0., 0.])
    with np.load(path) as data:
        action = data["applied_action_50hz"][:, :, :12]
        reference = data["arm_reference"]
        height = data["height_m"]
        valid = np.arange(len(action))[:, None] < data["steps"]
        arm = data["armor_impulse_Ns"]
        arm = arm[:, :, :2] + arm[:, :, 2:4]
        contact = (arm[..., 0] > .001*.02).all(2)
        supported = contact & (arm[..., 1] > 0).all(2) & (height > .05)
        engaged = np.zeros_like(valid)
        for i in range(1, len(engaged)):
            engaged[i] = (supported[i-1] | engaged[i-1]) & contact[i-1] & (height[i-1] > .025)
        np.testing.assert_array_equal(engaged[valid], data["grip"][:, :, 0][valid].astype(bool))
        active = valid & engaged & data["carry"].astype(bool)
        base = valid & ~active
        np.testing.assert_array_equal(reference[base].clip(-1, 1), action[base])
        def angle(u):
            return u*np.where(u >= 0, limits[:, 1]-home, home-limits[:, 0])
        prev = np.roll(angle(action), 1, axis=0)
        expected = (angle(reference)-prev).clip(-.008, .008)
        change = angle(action)-prev
        np.testing.assert_allclose(change[active], expected[active], atol=1e-6, rtol=0)
        effective = (abs(action-reference) > 1e-6).any(2) & active
        return dict(inactive=int(base.sum()), eligible=int(active.sum()), modified=int(effective.sum()),
                    modified_cases=int(effective.any(0).sum()), peak_rad=float(abs(change[active]).max()),
                    outside_gate=int((data["delta"][base] > 0).sum()))


def main(root):
    spec = json.loads((root/"spec.json").read_text())
    if spec["rates"]["limit"] != [.4, 0.]:
        raise ValueError("Expected unconditional carry-phase limit of 0.4 rad/s")
    model, _ = build_model()
    results = {seed: audit(root/f"{seed}-limit.npz", model.actuator_ctrlrange[2:])
               for seed in spec["seeds"]}
    print(results)
    (root/"rate-audit.json").write_text(json.dumps(results, indent=2), encoding="utf8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
