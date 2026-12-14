"""v2.2.1 include normalized action clipping as well as the downstream servo slew."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

from tacdex.model import build_model


def magnitudes(trace, mask):
    return [float(np.abs(delta[mask]).sum(dtype=np.float64)) for delta in trace]


def compute(folder, tag):
    model, _ = build_model()
    limits = model.actuator_ctrlrange[2:].astype(np.float32)
    home = np.array([-.55, -1.3, -1, 0, 0, 0, .55, -1.3, -1, 0, 0, 0], dtype=np.float32)
    trace = np.load(folder / (tag+"-commands.npz"))["frames"]
    with np.load(folder / (tag+".npz")) as data:
        active = np.arange(len(trace))[:, None] < data["steps"][None]
        safe = data["applied_action_50hz"][..., :12]
        impulse = data["armor_impulse_Ns"]
        arms = impulse[:, :, :2]+impulse[:, :, 2:4]
        dual = (arms[..., 0] > 2e-5).all(-1)
        raised = dual & (arms[..., 1] > 0).all(-1) & (data["height_m"] > .05)
        air = data["task"][None] == "Air"
        fall = data["dropped"]
        recent = fall.any(0)[None] & ~fall & (fall.argmax(0)[None]-np.arange(len(trace))[:, None] <= 25)
        tasks = data["task"]
    raw = trace[..., 79:91]
    # protect_chassis leaves the arms unchanged. At a clipped +/-1 both
    # targets necessarily have the same sign, since |delta| <= .010.
    assert np.abs(raw[active]).max() < .01001
    def unbounded(x):
        return x * np.where(x >= 0, limits[:, 1]-home, home-limits[:, 0])
    rad = unbounded(safe)-unbounded(safe-raw)
    target, servo = trace[..., 25:37], trace[..., 37:49]
    if np.any(np.abs(target[active]) > np.abs(rad[active])+2e-6):
        raise RuntimeError("Inconsistent joint conversion")
    if np.any(np.abs(servo[active]) > np.abs(target[active])+2e-6):
        raise RuntimeError("Inconsistent slew")
    wheels = trace[..., 73:75], trace[..., 75:77]
    def count(mask):
        mask = active & mask
        a, b, c, d, e = magnitudes((rad, target, servo, *wheels), mask)
        return dict(frames=int(mask.sum()), arm_changed=int(((np.abs(servo).max(2)>1e-5)&mask).sum()),
                    wheel_changed=int(((np.abs(wheels[1]).max(2)>1e-5)&mask).sum()),
                    raw_rad=a, clamped_rad=b, servo_rad=c, raw_rad_s=d, wheel_rad_s=e,
                    arm_ratio=c/a if a else None, wheel_ratio=e/d if d else None)
    pairs = [dict(case=i, task=task, **count(np.arange(len(tasks))[None] == i))
             for i, task in enumerate(tasks)]
    with (folder / (tag+"-by-case.csv")).open("w", newline="", encoding="utf8") as file:
        writer = csv.DictWriter(file, fieldnames=list(pairs[0]))
        writer.writeheader()
        writer.writerows(pairs)
    summary = {k: count(v) for k, v in dict(all=active, pre=~np.maximum.accumulate(dual, 0),
                                         dual=dual, raised=raised, air_raised=air & raised,
                                         air_before_drop=air & recent).items()}
    (folder / (tag+"-retention.json")).write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(tag, {k: (round(v["arm_ratio"], 5), round(v["wheel_ratio"], 5)) for k, v in summary.items()})


if __name__ == "__main__":
    for name in sys.argv[2:]:
        compute(Path(sys.argv[1]), name)
