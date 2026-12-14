#!/bin/bash
#SBATCH -J eskin-round4-grip
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 02:00:00
# Version 1.0. Submit once with sbatch on the L40 partition.
set -euo pipefail
export RUN="${SLURM_SUBMIT_DIR:-$PWD}"
if [[ ! -d "$RUN/round3-ab-25545" ]]; then
    RUN="$HOME/eskin/eskin-l40-v1/ESkin-Tactile-Controller-main/runs/l40-v1-1gFpwf"
fi
cd "$RUN/../.."
source .venv-l40/bin/activate
export PYTHONPATH="$PWD" PATH="$RUN/bin:$PATH" WANDB_MODE=offline MUJOCO_GL=egl PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
export OUT="$RUN/round4-grip-${SLURM_JOB_ID:?}"
mkdir "$OUT"
hostname
nvidia-smi --query-gpu=name,memory.total --format=csv
cat > "$OUT/experiment.py" <<'PY'
"""Version 1.0. Full-width, narrow and optional independent slow-speed comparison."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from tacdex.deployment import load_policy

OUT = Path(os.environ["OUT"])
RUN = Path(os.environ["RUN"])
START = RUN / "round2-25517/train/checkpoints/iter_0000010.pt"
REFERENCE = RUN / "round3-ab-25545"
DIGEST = "44316227676bae2b133e7e5606d0b1611a6bd14a7d1ce812e4e4f7e27d59fe1d"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def progress(stage, **data):
    path = OUT / "summary.json"
    summary = read(path) if path.exists() else {"version": "1.0", "scores": {}}
    scores = data.pop("scores", {})
    summary["scores"].update(scores)
    summary.update(stage=stage, **data)
    write(path, summary)


def profiles(state, branch):
    env = state["config"]["env"]
    armor, grasp = list(env["armor_profile"]), list(env["grasp_profile"])
    check(len(armor) == 15, "Expected full 15-value armor posture")
    if branch == "narrow":
        armor[3] -= 0.005
    elif branch == "slow":
        check(len(grasp) in (10, 14), "Checkpoint has no transport speed limit")
        grasp[7] *= 0.80
    else:
        check(branch == "original", "Unknown branch")
    return armor, grasp


def evaluate_worker(checkpoint, branch, split, folder):
    from tacdex import cartesian, evaluate
    from tacdex.env import BoxEnv

    state = load_policy(checkpoint)
    # For iter35 the trained configuration already includes the treatment.
    armor, grasp = profiles(state, branch if state["iteration"] == 10 else "original")
    state["config"]["env"].update(armor_profile=armor, grasp_profile=grasp)
    evaluate.load_policy = lambda path: state
    write(folder / "profiles.json", dict(armor=armor, grasp=grasp, checkpoint=str(checkpoint)))
    decode = cartesian.decode
    step = BoxEnv.step
    traces = {}
    planned = None

    def capture_decode(plan, kin, *args, **kwargs):
        nonlocal planned
        # decode rotates the half-gap vector without changing its norm.
        planned = 2 * plan[:, 3:6].norm(dim=1)
        return decode(plan, kin, *args, **kwargs)

    def capture_step(env, action):
        nonlocal planned
        check(planned is not None, "Missing geometric target in actor")
        result = step(env, action)
        p = env.p
        ids = [p.host.body(side + "_link4").id for side in ("l", "r")]
        points = env.feedback.forearm_points(p.pos[:, ids], p.rot[:, ids])
        values = dict(planned_gap_m=planned, actual_gap_m=(points[:, 0] - points[:, 1]).norm(dim=1),
                      applied_joint_target_rad=p.targets, applied_base_forward_normalized=env.previous[:, 12],
                      actual_joint_rad=p.q[:, p.arm_q], box_vz_m_s=p.v[:, -4],
                      dropped_latched=env.dropped)
        for key, value in values.items():
            traces.setdefault(key, []).append(value.detach().clone())
        planned = None
        return result

    cartesian.decode = capture_decode
    BoxEnv.step = capture_step
    evaluate.evaluate(checkpoint, folder, video=False, split=split)
    with np.load(folder / "replay.npz") as replay:
        shape = replay["box_pose_50hz"].shape[:2]
        arrays = {k: torch.stack(v).cpu().numpy() for k, v in traces.items()}
        for key, array in arrays.items():
            check(array.shape[:2] == shape and np.isfinite(array).all(), f"Invalid {key}")
    np.savez_compressed(folder / "diagnostics_50hz.npz", **arrays)
    write(folder / "trace_schema.json", dict(hz=50, time="step k ends at (k+1)*0.02 s; truncate each case at replay.seconds",
          planned_gap_m="Cartesian plan between the two link4 shell reference points, before IK, residual and trim.",
          actual_gap_m="3D distance between the same two shell points after physics.",
          applied_joint_target_rad="Final 12 joint targets sent to rate-limited servos, left then right.",
          forces="replay.npz armor_impulse_Ns / 0.02; columns normal and vertical force on box; load_groups labels."))


def train_worker(branch, folder):
    from tacdex import schedule, train
    armor, grasp = profiles(load_policy(START), branch)
    # Keep the repository's atomic checkpoint writer and W&B retention.
    train.SAVE_EVERY = schedule.SAVE_EVERY = 35
    train.run(512, 25, folder, resume=START, armor_profile=armor, grasp_profile=grasp)
    result = read(folder / "result.json")
    metrics = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()]
    check(result["updates"] == 25 and result["iteration"] == 35 and not result["overflow"], str(result))
    check([r["iteration"] for r in metrics] == list(range(11, 36)) and
          all(r["env_steps"] == r["iteration"] * 512 * 24 for r in metrics), "Incomplete training")
    final = load_policy(folder / "checkpoints/iter_0000035.pt")
    check(final["iteration"] == 35 and profiles(final, "original") == (armor, grasp), "Wrong trained profile")
    check(bool(final["algorithm"]["optimizer_state_dict"]["state"]), "Missing optimizer")


def execute(args, log):
    with log.open("w") as stream:
        subprocess.run([sys.executable, *map(str, args)], stdout=stream, stderr=subprocess.STDOUT, check=True)


def evaluate_branch(parent, branch, checkpoint, splits, reference):
    groups = {}
    for split in splits:
        folder = parent / branch / split
        folder.mkdir(parents=True)
        print("EVALUATING", branch, split, checkpoint, flush=True)
        execute([__file__, "evaluate", checkpoint, branch, split, folder], folder / "eval.log")
        execute(["tests/audit_carry.py", folder], folder / "audit.json")
        report, audit = read(folder / "evaluation.json"), read(folder / "audit.json")
        n = 24 if split == "fixed" else 96
        check(report["trained_updates"] == (10 if checkpoint == START else 35) and
              report["split"] == audit["split"] == split and len(report["cases"]) == n, "Unexpected run")
        online = {r["case"]: r for r in report["cases"] if r["task"] == "Carry"}
        check(set(online) == set(range(n//3, 2*n//3)), "Missing carry cases")
        other = reference.get(split)
        with np.load(folder / "replay.npz") as replay:
            if other:
                with np.load(other / "replay.npz") as prior:
                    for key in ("size", "start", "goal", "rotation", "scoring_points", "scoring_goal",
                                "box_weight_N", "load_groups"):
                        check(np.array_equal(replay[key], prior[key]), f"Scenario mismatch: {split}/{key}")
            loads, weights = replay["armor_impulse_Ns"], replay["box_weight_N"]
            names = list(replay["load_groups"])
        with np.load(folder / "diagnostics_50hz.npz") as diagnostics:
            first_drops = diagnostics["dropped_latched"]
            planned, actual = diagnostics["planned_gap_m"], diagnostics["actual_gap_m"]
        records = {}
        for entry in audit["cases"]:
            i = entry["case"]
            r = online[i]
            check(all(bool(r[k]) == bool(entry[k]) for k in ("armor_carry", "chassis_touched", "endpoint_loaded")),
                  f"Audit disagrees on case {i}")
            row = {k: bool(entry[k]) for k in ("armor_carry", "armor_transport", "chassis_touched", "endpoint_loaded")}
            row.update(airborne=r["air_steps"] > 0, dropped=bool(r["dropped"]), progress_m=entry["armor_progress_m"])
            frames = np.flatnonzero(first_drops[:round(r["seconds"] * 50), i])
            check(bool(len(frames)) == row["dropped"], f"Drop trace mismatch on {i}")
            if len(frames):
                t = int(frames[0])
                row["first_drop_s"] = (t + 1) / 50
                for label, lo, hi in (("pre400_200",20,10), ("pre200_100",10,5), ("pre100_0",5,0)):
                    sl = slice(max(0,t-lo), max(0,t-hi))
                    if sl.start == sl.stop:
                        continue
                    force = loads[sl,i].mean(0) * 50
                    left = force[[names.index(k) for k in ("left_forearm","left_upper")]].sum(0)
                    right = force[[names.index(k) for k in ("right_forearm","right_upper")]].sum(0)
                    row[label] = dict(left_N=left.tolist(), right_N=right.tolist(),
                        armor_over_weight=float((left[1]+right[1]+force[names.index("torso_armor"),1]) / weights[i]),
                        planned_gap_m=float(planned[sl,i].mean()), actual_gap_m=float(actual[sl,i].mean()))
            records[i] = row
        check(set(records) == set(online), "Incomplete audit")
        counts = {k: sum(row[k] for row in records.values()) for k in
                  ("armor_carry","armor_transport","chassis_touched","endpoint_loaded","airborne","dropped")}
        groups[split] = dict(counts=counts, cases=records)
        write(folder / "carry.json", groups[split])
        label = f"{parent.name}/{branch}/{split}"
        progress("evaluating", scores={label: counts})
        print("SCORE", branch, split, counts, flush=True)
    return groups


def decision(base, candidate):
    conditions = {}
    for split in base:
        a, b = base[split]["counts"], candidate[split]["counts"]
        for key in ("armor_carry", "airborne"):
            conditions[f"{split}_{key}_maintained"] = b[key] >= a[key]
        for key in ("dropped", "chassis_touched", "endpoint_loaded"):
            conditions[f"{split}_{key}_not_increased"] = b[key] <= a[key]
    if "fixed" in base:
        conditions["case14_success"] = candidate["fixed"]["cases"][14]["armor_carry"]
    conditions["strict_success_gained"] = any(candidate[s]["counts"]["armor_carry"] >
                                               base[s]["counts"]["armor_carry"] for s in base)
    return dict(pass_gate=all(conditions.values()), conditions=conditions)


def main():
    previous = read(REFERENCE / "experiment.json")
    check(sha(START) == previous["resume_sha256"] == DIGEST, "Starting checkpoint mismatch")
    state = load_policy(START)
    check(state["iteration"] == 10 and state["config"]["seed"] == 42 and
          state["config"]["num_envs"] == 512 and state["config"]["ppo"]["num_steps_per_env"] == 24 and
          bool(state["algorithm"]["optimizer_state_dict"]["state"]), "Checkpoint configuration mismatch")
    armor, grasp = profiles(state, "original")
    progress("starting", start_sha256=DIGEST, job=os.environ["SLURM_JOB_ID"])
    write(OUT/"experiment.json",dict(version="1.0", start=str(START), sha256=DIGEST, original_armor=armor,
          original_grasp=grasp, narrow_half_gap_delta_m=-0.005, slow_linear_cap_multiplier=0.80,
          gate="Strict gain in at least one split, no strict/airborne regressions or extra drops/chassis/wrist events in either split and fixed #14 successful.",
          training="If qualified, paired 25 updates each from the same iter10 checkpoint and optimizer; no extra drop reward."))
    frozen = OUT / "frozen"
    splits = ("fixed", "unseen")
    refs = {s: REFERENCE / ("baseline-"+s) for s in splits}
    results = {"original": evaluate_branch(frozen,"original",START,splits,refs)}
    refs = {s: frozen / "original" / s for s in splits}
    results["narrow"] = evaluate_branch(frozen,"narrow",START,splits,refs)
    gates = {"narrow": decision(results["original"],results["narrow"])}
    winner = "narrow" if gates["narrow"]["pass_gate"] else None
    still_loses_support = any(results["narrow"]["fixed"]["cases"][i].get("pre100_0",{}).get("armor_over_weight",1) < 0.5
                              for i in (8,15))
    if not winner and still_loses_support and len(grasp) in (10,14):
        results["slow"] = evaluate_branch(frozen,"slow",START,splits,refs)
        gates["slow"] = decision(results["original"],results["slow"])
        winner = "slow" if gates["slow"]["pass_gate"] else None
    result = dict(frozen=results, gates=gates, selected=winner, narrow_target_still_loses_support=still_loses_support,
                  speed_cap_supported=len(grasp) in (10,14))
    write(OUT/"selection.json",result)
    progress("selection", selected=winner, gates=gates, speed_cap_supported=len(grasp) in (10,14),
             narrow_target_still_loses_support=still_loses_support)
    print("SELECTED",winner,"GATES",gates,flush=True)
    if winner:
        trained = {}
        training = OUT/"trained"
        for branch in ("original",winner):
            folder = training / branch / "train"
            folder.mkdir(parents=True)
            print("TRAINING",branch,flush=True)
            progress("training", training_branch=branch)
            execute([__file__, "train", branch, folder], folder/"train.log")
            checkpoint = folder/"checkpoints/iter_0000035.pt"
            trained[branch] = evaluate_branch(training,branch,checkpoint,(*splits,"verification"),refs)
            if branch == "original":
                refs["verification"] = training/branch/"verification"
        result["trained"] = trained
        result["trained_comparison"] = decision(trained["original"],trained[winner])
        result["verification_strict_gain"] = (trained[winner]["verification"]["counts"]["armor_carry"] -
                                              trained["original"]["verification"]["counts"]["armor_carry"])
    write(OUT/"finished.json",result)
    progress("finished", selected=winner, trained=bool(winner),
             trained_comparison=result.get("trained_comparison"),
             verification_strict_gain=result.get("verification_strict_gain"))
    print("FINISHED",OUT,flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        main()
    elif sys.argv[1] == "train":
        train_worker(sys.argv[2],Path(sys.argv[3]))
    elif sys.argv[1] == "evaluate":
        evaluate_worker(Path(sys.argv[2]),sys.argv[3],sys.argv[4],Path(sys.argv[5]))
PY
python "$OUT/experiment.py"
