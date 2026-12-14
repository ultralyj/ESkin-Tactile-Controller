#!/bin/bash
#SBATCH -J eskin-round3-ab
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 02:00:00
# Version 1.0. Submit from the parent of round2-25517.
set -euo pipefail
export RUN="$PWD"
cd ../..
source .venv-l40/bin/activate
export PYTHONPATH="$PWD" PATH="$RUN/bin:$PATH" WANDB_MODE=offline MUJOCO_GL=egl PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
hostname
nvidia-smi --query-gpu=name,memory.total --format=csv
python - <<'PY'
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from tacdex import env as original_env, train as original_train
from tacdex.deployment import load_policy

RUN = Path(os.environ["RUN"]).resolve()
PREVIOUS = RUN / "round2-25517"
START = PREVIOUS / "train/checkpoints/iter_0000010.pt"
OUT = RUN / ("round3-ab-" + os.environ["SLURM_JOB_ID"])
N, HORIZON, UPDATES, FIRST, LAST = 512, 24, 25, 10, 35
SPLITS = {"fixed": (24, PREVIOUS / "iter-10"), "unseen": (96, PREVIOUS / "unseen-start")}
SCENARIO_KEYS = (
    "size", "start", "goal", "rotation", "scoring_points", "scoring_goal",
    "box_weight_N", "load_groups",
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read(path):
    return json.loads(path.read_text())


def write(path, content):
    path.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def replace_once(source, old, new):
    require(source.count(old) == 1, f"Unexpected upstream source at {old!r}")
    return source.replace(old, new, 1)


def execute(args, log):
    with log.open("w") as stream:
        subprocess.run([sys.executable, *map(str, args)], stdout=stream,
                       stderr=subprocess.STDOUT, check=True)


def scenario_match(folder, reference, count):
    with np.load(folder / "replay.npz") as actual, np.load(reference / "replay.npz") as expected:
        for key in SCENARIO_KEYS:
            require(np.array_equal(actual[key], expected[key]), f"{folder}: scenario mismatch in {key}")
        require(actual["size"].shape == (count, 3), f"{folder}: wrong scenario count")


def score(folder, split, count, iteration):
    report = read(folder / "evaluation.json")
    audit = read(folder / "audit.json")
    require(report["split"] == audit["split"] == split, f"{folder}: wrong evaluation split")
    require(report["trained_updates"] == iteration, f"{folder}: wrong checkpoint iteration")
    require([row["case"] for row in report["cases"]] == list(range(count)),
            f"{folder}: incomplete full split")
    carry_ids = set(range(count // 3, 2 * count // 3))
    online = {row["case"]: row for row in report["cases"] if row["task"] == "Carry"}
    audited = {row["case"]: row for row in audit["cases"]}
    require(set(online) == set(audited) == carry_ids and len(audit["cases"]) == len(carry_ids),
            f"{folder}: incomplete carry audit")
    rows = []
    for case in sorted(carry_ids):
        row, check = online[case], audited[case]
        for key in ("armor_carry", "chassis_touched", "endpoint_loaded"):
            require(bool(row[key]) == bool(check[key]), f"{folder}: audit mismatch in {key}, case {case}")
        rows.append(dict(
            **check, dropped=bool(row["dropped"]), airborne=row["air_steps"] > 0,
            reached=bool(row["reached"]), held=bool(row["held"]),
            max_height_m=row["max_height"], air_steps=row["air_steps"],
        ))
    keys = ("armor_carry", "armor_transport", "dropped", "airborne",
            "chassis_touched", "endpoint_loaded", "reached", "held")
    counts = {key: sum(bool(row[key]) for row in rows) for key in keys}
    counts["dropped_after_airborne"] = sum(row["airborne"] and row["dropped"] for row in rows)
    counts["transport_and_dropped"] = sum(row["armor_transport"] and row["dropped"] for row in rows)
    counts["drop_rate_all"] = counts["dropped"] / len(rows)
    counts["drop_rate_after_airborne"] = (
        counts["dropped_after_airborne"] / counts["airborne"] if counts["airborne"] else None
    )
    return dict(full_split_cases=count, carry_cases=len(rows), counts=counts, cases=rows)


def evaluate(checkpoint, folder, split, count, reference, iteration):
    folder.mkdir()
    execute(["-m", "tacdex.evaluate", checkpoint, "--out", folder,
             "--split", split, "--no-video"], folder / "eval.log")
    scenario_match(folder, reference, count)
    execute(["tests/audit_carry.py", folder], folder / "audit.json")
    result = score(folder, split, count, iteration)
    write(folder / "carry.json", result)
    print("SCORE", folder, result["counts"], flush=True)
    return result


state = load_policy(START)
config = state["config"]
optimizer = state["algorithm"].get("optimizer_state_dict")
require(isinstance(optimizer, dict) and bool(optimizer.get("state")), "Missing populated PPO optimizer")
require(state["iteration"] == FIRST and config["seed"] == 42 and config["num_envs"] == N,
        "Wrong checkpoint iteration, seed, or environment count")
require(config["ppo"]["num_steps_per_env"] == HORIZON, "Wrong PPO rollout horizon")
require(config["env"].get("armor_profile") and not config["env"].get("adaptive")
        and config["env"].get("kind") != "mixed", "Expected non-adaptive single-box armor mode")
selection = read(PREVIOUS / "selection.json")
require(selection["branch"] == "arms" and selection["factor"] == 0.5, "Wrong round-2 selection")
scale = state["algorithm"]["actor_state_dict"]["scale"]
distilled_scale = load_policy(RUN / "student-armor-before.pt")["algorithm"]["actor_state_dict"]["scale"]
require(scale.shape == (14,) and torch.equal(scale[:12], distilled_scale[:12] * 0.5)
        and bool((scale[:12] > 0).all()) and bool((scale[12:] == 0).all()),
        "Wrong residual scaling")
for _, reference in SPLITS.values():
    require((reference / "replay.npz").is_file(), f"Missing prior split replay {reference}")

OUT.mkdir()
start_digest = sha(START)
write(OUT / "experiment.json", dict(
    version="1.0", seed=42, num_envs=N, horizon=HORIZON, updates=UPDATES,
    new_environment_steps=N * HORIZON * UPDATES, resume=str(START),
    resume_sha256=start_digest, first_iteration=FIRST, final_iteration=LAST,
    arm_scale_factor=0.5, base_scale_factor=0.0, adaptive=False,
    first_drop_penalty={"A": 0.0, "B": 2.0},
))

env_source = Path(original_env.__file__).read_text(encoding="utf-8")
env_common = replace_once(env_source, "                height_m=height,",
                          "                first_drop_fraction=first_drop.float(),\n                height_m=height,")
env_treatment = replace_once(env_common, "        self.prev_error.copy_(err)",
                             "        reward -= 2.0 * first_drop\n        self.prev_error.copy_(err)")
train_source = Path(original_train.__file__).read_text(encoding="utf-8")
lo = train_source.index("            if it % SAVE_EVERY == 0:")
hi = train_source.index("            if it % VIDEO_EVERY", lo)
train_source = train_source[:lo] + '''            if it == 35:
                directory = path / "checkpoints"
                directory.mkdir(exist_ok=True)
                target = directory / f"iter_{it:07d}.pt"
                torch.save(dict(algorithm=alg.save(), iteration=it, config=config), target.with_suffix(".tmp"))
                target.with_suffix(".tmp").replace(target)
''' + train_source[hi:]
train_source = replace_once(train_source, "        checkpoint_interval=SAVE_EVERY,",
                            "        checkpoint_updates=[35],\n"
                            '        first_drop_penalty=float(os.environ["ROUND3_FIRST_DROP_PENALTY"]),')
train_source = replace_once(train_source, "        checkpoints_kept=KEEP,", "        checkpoints_kept=1,")
wrapper = """
import os, sys
from pathlib import Path
from tacdex import env
folder, checkpoint, penalty = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
os.environ["ROUND3_FIRST_DROP_PENALTY"] = penalty
source = folder / "env_round3.py"
exec(compile(source.read_text(encoding="utf-8"), str(source), "exec"), vars(env))
from tacdex import train
source = folder / "train_round3.py"
exec(compile(source.read_text(encoding="utf-8"), str(source), "exec"), vars(train))
train.run(512, 25, folder / "train", resume=checkpoint, adaptive=False)
"""


def train_branch(label, source, penalty):
    folder = OUT / label
    folder.mkdir()
    (folder / "env_round3.py").write_text(source, encoding="utf-8")
    (folder / "train_round3.py").write_text(train_source, encoding="utf-8")
    require(sha(START) == start_digest, "Starting checkpoint changed")
    execute(["-c", wrapper, folder, START, penalty], folder / "train.log")
    training = folder / "train"
    metrics = [json.loads(line) for line in (training / "metrics.jsonl").read_text().splitlines()]
    require([m["iteration"] for m in metrics] == list(range(FIRST + 1, LAST + 1)),
            f"{label}: missing or duplicated updates")
    for row in metrics:
        require(row["env_steps"] == row["iteration"] * N * HORIZON,
                f"{label}: incorrect environment step count")
        value = row["first_drop_fraction"]
        require(0.0 <= value <= 1.0, f"{label}: invalid first-drop rate")
    triggers = sum(round(row["first_drop_fraction"] * N * HORIZON) for row in metrics)
    write(folder / "first_drop.json", dict(
        potential_triggers=triggers, penalized_triggers=triggers if penalty else 0,
        world_steps=N * HORIZON * UPDATES,
        first_drop_fraction=triggers / (N * HORIZON * UPDATES),
    ))
    result = read(training / "result.json")
    require(result["iteration"] == LAST and result["updates"] == UPDATES and not result["overflow"],
            f"{label}: training did not complete cleanly")
    path = training / "checkpoints" / f"iter_{LAST:07d}.pt"
    trained = load_policy(path)
    require(trained["iteration"] == LAST and torch.equal(trained["algorithm"]["actor_state_dict"]["scale"], scale),
            f"{label}: wrong final checkpoint or changed residual scale")
    require(json.loads(json.dumps(trained["config"])) == read(training / "config.json"),
            f"{label}: checkpoint and saved configuration differ")
    branch_config = deepcopy(trained["config"])
    require(branch_config.pop("first_drop_penalty") == penalty, f"{label}: wrong first-drop penalty")
    require(not branch_config["env"].get("adaptive"), f"{label}: adaptive unexpectedly active")
    return path, branch_config


baseline = {
    split: evaluate(START, OUT / f"baseline-{split}", split, count, reference, FIRST)
    for split, (count, reference) in SPLITS.items()
}
path_a, cfg_a = train_branch("A", env_common, 0.0)
path_b, cfg_b = train_branch("B", env_treatment, 2.0)
require(cfg_a == cfg_b, "A and B configurations differ beyond the first-drop penalty")
pairing = {}
for split, (count, _) in SPLITS.items():
    reference = OUT / f"baseline-{split}"
    a = evaluate(path_a, OUT / "A" / split, split, count, reference, LAST)
    b = evaluate(path_b, OUT / "B" / split, split, count, reference, LAST)
    keys = ("armor_carry", "armor_transport", "dropped", "airborne",
            "chassis_touched", "endpoint_loaded")
    paired_changes = {
        key: {
            "A_only": [x["case"] for x, y in zip(a["cases"], b["cases"]) if x[key] and not y[key]],
            "B_only": [x["case"] for x, y in zip(a["cases"], b["cases"]) if y[key] and not x[key]],
        }
        for key in keys
    }
    pairing[split] = dict(baseline=baseline[split], A=a, B=b, paired_changes=paired_changes)

write(OUT / "finished.json", dict(
    comparisons=pairing, first_drop={branch: read(OUT / branch / "first_drop.json") for branch in ("A", "B")}
))
print("DONE", OUT, flush=True)
PY
