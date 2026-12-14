#!/bin/bash
#SBATCH -J eskin-round5-terminal
#SBATCH -p l40
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 02:00:00
# Version 1.0. Paired, frozen-policy evaluation only.
set -euo pipefail
export RUN="$HOME/eskin/eskin-l40-v1/ESkin-Tactile-Controller-main/runs/l40-v1-1gFpwf"
cd "$RUN/../.."
source .venv-l40/bin/activate
export PYTHONPATH="$PWD" PATH="$RUN/bin:$PATH" WANDB_MODE=offline MUJOCO_GL=egl PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
export OUT="$RUN/round5-terminal-${SLURM_JOB_ID:?}"
mkdir "$OUT"
hostname
nvidia-smi --query-gpu=name,memory.total --format=csv
cat > "$OUT/experiment.py" <<'PY'
"""Version 1.0. Paired repeatability, one terminal gain and locked verification."""
import hashlib
import importlib.util
import os
from pathlib import Path
import sys

import numpy as np
import torch

OUT = Path(os.environ["OUT"])
R4 = Path(os.environ["RUN"]) / "round4-grip-26491"
source = R4 / "experiment.py"
with source.open("rb") as stream:
    assert hashlib.file_digest(stream, "sha256").hexdigest() == "b3f093805b17f05b10915ae43248ee2e5d3f20e594afadbf8dad299abb382409"
spec = importlib.util.spec_from_file_location("round4_analysis", source)
r4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r4)
# Its scoring, scenario checks and audit remain unchanged. Send each child evaluation
# to this file so it can record the additional online fields for all branches.
r4.__file__ = str(Path(__file__).resolve())
SPLITS = ("fixed", "unseen")
BRANCHES = ("original", "slow", "terminal")
FOCUS = {"fixed": (8, 14, 15), "unseen": (47,), "verification": ()}


def terminal_gain(xy_error):
    # Smoothstep, positive at zero error. Unit slope outside the transition band
    # refers to the original command law; its multiplier is exactly one past 6 cm.
    t = ((xy_error - 0.02) / 0.04).clamp(0, 1)
    return 0.5 + 0.5 * t.square() * (3 - 2 * t)


def worker(checkpoint, branch, split, folder):
    from tacdex import cartesian
    from tacdex.env import BoxEnv

    assert branch in BRANCHES
    old_align = cartesian.align_with_armor
    old_step = BoxEnv.step
    last = {}
    traces = {}

    def align(action, kinematics, trim, home, upper, lower):
        gains, blend, _, _, shift, _ = trim.split([9, 1, 12, 3, 3, 3], 1)
        error = shift[:, :2].norm(dim=1)
        gain = terminal_gain(error) if branch == "terminal" else torch.ones_like(error)
        # Only index 6 feeds longitudinal base correction in align_with_armor.
        # Original trim blend is applied there; the approach/transport term is unchanged.
        actual_trim = trim
        if branch == "terminal":
            actual_trim = trim.clone()
            actual_trim[:, 6] = gains[:, 6] * gain
        last.update(terminal_blend=blend[:, 0], box_xy_error_m=error, terminal_gain_factor=gain)
        return old_align(action, kinematics, actual_trim, home, upper, lower)

    def capture(env, action):
        r4.check("terminal_blend" in last, "Missing trim signal before evaluation step")
        result = old_step(env, action)
        metrics = result[3]["metrics"]
        for key, value in dict(**last, scoring_error_m=metrics["error_m"],
                               clearance_m=metrics["height_m"], tipped_latched=env.tipped).items():
            traces.setdefault(key, []).append(value.detach().clone())
        last.clear()
        return result

    cartesian.align_with_armor = align
    BoxEnv.step = capture
    r4.evaluate_worker(checkpoint, "original" if branch == "original" else "slow", split, folder)
    arrays = {key: torch.stack(values).cpu().numpy() for key, values in traces.items()}
    with np.load(folder / "diagnostics_50hz.npz") as old:
        shape = old["actual_gap_m"].shape
    assert all(x.shape == shape and np.isfinite(x).all() for x in arrays.values())
    np.savez_compressed(folder/"terminal_50hz.npz", **arrays)


def longest(mask):
    transitions = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
    return int((transitions[:, 1] - transitions[:, 0]).max(initial=0))


def case_details(folder, group):
    report = r4.read(folder/"evaluation.json")
    split = report["split"]
    online = {r["case"]: r for r in report["cases"] if r["task"] == "Carry"}
    summary = {}
    with np.load(folder/"terminal_50hz.npz") as trace:
        fields = {key: trace[key] for key in trace.files}
    for case, row in group["cases"].items():
        stop = round(online[case]["seconds"] * 50)
        error = fields["scoring_error_m"][:stop, case]
        above = fields["clearance_m"][:stop, case] > 0.05
        upright = ~fields["tipped_latched"][:stop, case]
        aligned = error < 0.02
        active = (fields["terminal_blend"][:stop, case] > 0) & (fields["box_xy_error_m"][:stop, case] < 0.06)
        valid_frames = longest(above & upright & aligned)
        r4.check(not row["armor_carry"] or valid_frames >= 25, f"Strict # {case} lacks 25 valid frames")
        summary[case] = dict(strict=bool(row["armor_carry"]), longest_below_2cm_frames=longest(aligned),
                             longest_valid_frames=valid_frames, end_error_m=float(error[-1]),
                             dropped=row["dropped"], airborne=row["airborne"],
                             first_drop_s=row.get("first_drop_s"), supported_progress_m=row["progress_m"],
                             terminal_near_frames=int(active.sum()))
    r4.write(folder/"streaks.json",summary)
    return dict(counts=group["counts"], focus={str(i):summary[i] for i in FOCUS[split]},
                strict_ids=[i for i in summary if summary[i]["strict"]])


def evaluate(batch, branch, split, ref):
    parent = OUT / batch
    result = r4.evaluate_branch(parent, branch, r4.START, (split,), {split:ref} if ref else {})
    folder = parent / branch / split
    summary = case_details(folder, result[split])
    r4.progress("evaluating", scores={f"{batch}/{branch}/{split}": summary})
    print("FOCUS",batch,branch,split,summary,flush=True)
    return summary


def reproduced(groups):
    return all(groups[b][s]["focus"][i]["strict"] == wanted
               for b,s,i,wanted in (("original","fixed","14",True),("original","unseen","47",False),
                                    ("slow","fixed","14",False),("slow","unseen","47",True)))


def no_side_effects(candidate, control):
    a, b = candidate["counts"], control["counts"]
    return (a["airborne"] >= b["airborne"] and
            all(a[k] <= b[k] for k in ("dropped","chassis_touched","endpoint_loaded")))


def recommendation(repeats, verify):
    checks = {}
    for k, groups in repeats.items():
        candidate = groups["terminal"]
        checks[f"{k}_both_targets_pass"] = (candidate["fixed"]["focus"]["14"]["strict"] and
                                            candidate["unseen"]["focus"]["47"]["strict"])
        for s in SPLITS:
            checks[f"{k}_{s}_retain_successes"] = all(
                set(groups[b][s]["strict_ids"]) <= set(candidate[s]["strict_ids"]) for b in ("original","slow"))
            checks[f"{k}_{s}_counts_vs_slow"] = no_side_effects(candidate[s],groups["slow"][s])
    checks["verification_gain_vs_original"] = verify["terminal"]["counts"]["armor_carry"] > verify["original"]["counts"]["armor_carry"]
    checks["verification_retain_slow_cases"] = set(verify["slow"]["strict_ids"]) <= set(verify["terminal"]["strict_ids"])
    checks["verification_counts_vs_slow"] = no_side_effects(verify["terminal"],verify["slow"])
    return checks


def main():
    r4.check(r4.sha(r4.START) == r4.DIGEST, "Checkpoint SHA-256 mismatch")
    r4.check(r4.read(R4/"summary.json")["stage"] == "finished", "Round4 incomplete")
    r4.write(OUT/"design.json",dict(version="1.0", start_sha256=r4.DIGEST, readout_hz=50, ppo_updates=0,
             seed=42, fixed_batch=24, unseen_batch=96, verification_batch=96, repeat_count=2,
             controls="Independent fresh processes, original and grasp_profile[7]*0.8 only. All other profile entries are loaded from iter10.",
             candidate="80% plus smooth terminal longitudinal trim-gain scaling from 0.5 at <=2 cm to 1 at >=6 cm horizontal box-centre error. Near trim is gated by the existing controller.",
             streak="Longest run with online symmetric point-cloud error <2cm, box-bottom clearance >5cm and upright. Strict score additionally uses transport/hold, clean support and whole-episode load audit.",
             recommendation="Consider 100-update paired trial only if both development targets pass twice, existing strict successes are retained, guard counts hold versus slow, and verification beats original while retaining slow successes."))
    r4.progress("starting",job=os.environ["SLURM_JOB_ID"],ppo_updates=0)
    repeats = {}
    refs = {s:R4/"frozen"/"original"/s for s in SPLITS}
    for k, order in (("pair1",("original","slow")),("pair2",("slow","original"))):
        groups = repeats.setdefault(k,{})
        for branch in order:
            groups[branch] = {s:evaluate(k,branch,s,refs[s]) for s in SPLITS}
    flags = {k:reproduced(groups) for k,groups in repeats.items()}
    r4.progress("repeatability_checked",pair_reproduced=flags)
    if not all(flags.values()):
        r4.progress("finished",candidate_evaluated=False, verification_evaluated=False,
                    consider_100_updates=False, reason="Target trade-off did not reproduce in both control pairs.")
        r4.write(OUT/"finished.json",r4.read(OUT/"summary.json"))
        print("FINISHED: repeatability gate stopped the experiment",flush=True)
        return
    for k, groups in repeats.items():
        groups["terminal"] = {s:evaluate(k,"terminal",s,refs[s]) for s in SPLITS}
    verify = {}
    for branch in BRANCHES:
        ref = None if branch == "original" else OUT/"holdout"/"original"/"verification"
        verify[branch] = evaluate("holdout",branch,"verification",ref)
    checks = recommendation(repeats,verify)
    r4.progress("finished",candidate_evaluated=True,verification_evaluated=True,
                recommendation_checks=checks,consider_100_updates=all(checks.values()))
    r4.write(OUT/"finished.json",r4.read(OUT/"summary.json"))
    print("FINISHED",OUT,checks,flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        main()
    else:
        assert sys.argv[1] == "evaluate"
        worker(Path(sys.argv[2]),sys.argv[3],sys.argv[4],Path(sys.argv[5]))
PY
python "$OUT/experiment.py"
