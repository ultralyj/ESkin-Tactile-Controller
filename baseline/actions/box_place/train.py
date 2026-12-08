"""Train v1.1 by evaluating fitted arm trajectories against complete placement episodes."""
import csv
import os
from pathlib import Path

import mujoco
import numpy as np

from level_motion import DESCENT_SAMPLES, HOLD_SAMPLES, LIFT_SAMPLES, episode
from train_v1 import TRAIN, TEST, save

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "results" / "v1.1"


def commands_for(lift, stop):
    """Hold the selected loaded pose, then interpolate the return branch."""
    path = lift[:stop]
    indices = np.linspace(stop - 1, 0, DESCENT_SAMPLES)
    lower = indices.astype(int)
    fraction = (indices - lower)[:, None, None]
    descent = path[lower] + fraction * (path[np.minimum(lower + 1, stop - 1)] - path[lower])
    ascent = np.concatenate((path, np.repeat(path[-1:], LIFT_SAMPLES - stop, axis=0)))
    hold = np.repeat(path[-1:], HOLD_SAMPLES, axis=0)
    return np.concatenate((ascent, hold, descent))


def evaluate(commands, offsets):
    results = []
    for offset in offsets:
        result = episode(commands, offset)
        print(offset, result["reason"], flush=True)
        results.append(dict(offset_x_y_yaw=offset, **result))
    return results


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    meta = dict(version="1.1", mujoco=mujoco.__version__, physics_timestep_s=.002,
                box_size_m=[.4, .5, .7], box_mass_kg=.2)
    ranking = []
    with np.load(ROOT / "lift_templates.npz", allow_pickle=False) as templates:
        for template, stop in [("lift_a", 138), ("lift_b", 132)]:
            commands = commands_for(templates[template], stop)
            trials = evaluate(commands, TRAIN)
            ranking.append(dict(template=template, stop=stop, trials=trials,
                                passed=sum(t["passed"] for t in trials),
                                mean_cost=float(np.mean([t["cost"] for t in trials]))))
        ranking.sort(key=lambda r: (-r["passed"], r["mean_cost"]))
        best = ranking[0]
        save(OUTPUT / "training.json", dict(**meta, method="complete-episode search over fitted joint trajectories",
                                            ranking=ranking))
        if best["passed"] != len(TRAIN):
            raise SystemExit("No candidate passed all training poses")
        commands = commands_for(templates[best["template"]], best["stop"])
    temp = OUTPUT / f"policy.{os.getpid()}.npz"
    np.savez_compressed(temp, commands=commands, template=best["template"], stop=best["stop"])
    temp.replace(OUTPUT / "policy.npz")
    tests = evaluate(commands, TEST)
    save(OUTPUT / "evaluation.json", dict(**meta, template=best["template"], stop=best["stop"],
                                         passed=sum(t["passed"] for t in tests), total=len(tests), cases=tests))
    rows = []
    nominal = episode(commands, trace=rows)
    if not nominal["passed"]:
        raise RuntimeError(nominal["reason"])
    with (OUTPUT / "nominal_trace.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Train {best['passed']}/{len(TRAIN)}, held-out {sum(t['passed'] for t in tests)}/{len(tests)}")


if __name__ == "__main__":
    main()
