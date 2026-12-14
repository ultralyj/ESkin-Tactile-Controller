"""Round 6 v1.1: frozen controls and paired continuous PPO learning curves."""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
RUN = Path(os.environ.get("RUN", HERE.parent)).resolve()
OUT = Path(os.environ.get("OUT", HERE)).resolve()
R4_DIR = RUN / "round4-grip-26491"
R4_HASH = "b3f093805b17f05b10915ae43248ee2e5d3f20e594afadbf8dad299abb382409"
SPLITS = ("fixed", "unseen")
TRAIN_BRANCHES = ("slow", "damped")
CONTROLS = ("original", "slow")
FIRST = 10
MILESTONES = (35, 60, 110)
FINAL = MILESTONES[-1]
VERSION = "1.1"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def accounting():
    """Only complete, sequentially logged PPO updates count, even after a job interruption."""
    counts = {}
    for branch in TRAIN_BRANCHES:
        log = OUT / "trained" / branch / "train" / "metrics.jsonl"
        count = 0
        if log.is_file():
            with log.open() as stream:
                for line in stream:
                    if not line.endswith("\n"):
                        break
                    row = json.loads(line)
                    require(row["iteration"] == FIRST + count + 1, f"Invalid update sequence: {log}")
                    count += 1
        counts[branch] = count
    return dict(updates_per_branch=counts, ppo_updates=sum(counts.values()))


def update_status():
    """Available after timeout without a functioning GPU or project dependencies."""
    path = OUT / "summary.json"
    summary = json.loads(path.read_text()) if path.exists() else {"version": VERSION, "stage": "startup"}
    summary.update(accounting())
    pending = path.with_suffix(".status.tmp")
    pending.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    pending.replace(path)
    print(json.dumps({k: summary[k] for k in ("stage", "ppo_updates", "updates_per_branch")}))


def load_r4():
    source = R4_DIR / "experiment.py"
    require(sha(source) == R4_HASH, f"Unexpected archived R4 driver: {source}")
    os.environ.update(RUN=str(RUN), OUT=str(OUT))
    spec = importlib.util.spec_from_file_location("round4_reference", source)
    r4 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(r4)
    # R4 dispatches fresh evaluator subprocesses using its module-level __file__.
    r4.__file__ = str(Path(__file__).resolve())
    return r4


def runtime(branch):
    import damping

    require(branch in (*CONTROLS, "damped"), f"Unknown branch: {branch}")
    return dict(version=VERSION, branch=branch, damping=branch == "damped",
                speed_cap_multiplier=1.0 if branch == "original" else 0.8,
                damping_config=damping.CONFIG if branch == "damped" else None,
                damping_sha256=sha(HERE / "damping.py"), driver_sha256=sha(__file__),
                reference_driver_sha256=R4_HASH,
                support_sha256={name: sha(HERE / name) for name in ("training.py", "scoring.py", "exposure.py")})


def activate(branch):
    if branch == "damped":
        import damping
        damping.install()


def load_bound(r4, checkpoint):
    receipt = r4.read(checkpoint.with_suffix(".runtime.json"))
    require(sha(checkpoint) == receipt["checkpoint_sha256"], "Trained checkpoint digest mismatch")
    state = r4.load_policy(checkpoint)
    iteration = state["iteration"]
    require(iteration in MILESTONES and checkpoint.name == f"iter_{iteration:07d}.pt"
            and receipt["iteration"] == iteration and receipt["updates"] == iteration - FIRST
            and receipt["start_sha256"] == r4.DIGEST, "Wrong milestone or starting checkpoint")
    recipe = state["round6_runtime"]
    require(recipe == receipt["runtime"] == runtime(recipe["branch"]), "Runtime or archived code mismatch")
    require(recipe["branch"] in TRAIN_BRANCHES, "Unknown training branch")
    return recipe["branch"]


def train(r4, branch, folder):
    import training

    require(branch in TRAIN_BRANCHES, "Unknown training branch")
    activate(branch)
    refs = {s: R4_DIR / "frozen" / "original" / s for s in SPLITS}
    refs["verification"] = OUT / "pretrain" / "slow" / "verification"

    def evaluate_milestone(iteration, checkpoint):
        parent = OUT / f"plus_{iteration-FIRST}"
        scores = score(r4, parent, branch, checkpoint, (*SPLITS, "verification"), refs)
        r4.write(parent / branch / "scores.json", scores)
        r4.progress("training_checkpoint_evaluated", active_branch=branch,
                    latest_evaluated_iteration=iteration, **accounting())

    training.train(r4, branch, folder, runtime(branch), FIRST, MILESTONES,
                   on_milestone=evaluate_milestone)


def trace_focus(branch, case):
    """Read a single case's treatment before/after velocity limiting, once per env step."""
    import torch
    import damping
    from tacdex import cartesian
    from tacdex.env import BoxEnv

    align, protect, step = cartesian.align_with_armor, cartesian.protect_chassis, BoxEnv.step
    latest = {}
    frames = []

    def capture_align(action, kinematics, trim, *args):
        aligned = align(action, kinematics, trim, *args)
        neutral = damping.terminal_drive(action[case:case+1], trim[case:case+1], trim.new_zeros(1))[0]
        latest["blend"] = trim[case, 9]
        latest["xy_m"] = trim[case, 25:27].norm()
        latest["raw"] = trim[case, 31] if branch == "damped" else trim.new_zeros(())
        latest["delta"] = aligned[case, 12] - neutral
        latest["sent_delta"] = latest["delta"]
        return aligned

    def capture_protect(action, adjust):
        final = protect(action, adjust)
        if "delta" in latest:
            alternative = action[case:case+1].clone()
            # Actor and BoxEnv.step can both apply protection in sequence.
            alternative[:, 12] -= latest["sent_delta"]
            latest["sent_delta"] = final[case, 12] - protect(alternative, adjust[case:case+1])[0, 12]
        return final

    def capture_step(env, action):
        result = step(env, action)
        metrics = result[3]["metrics"]
        frames.append(torch.stack([latest[k] for k in ("blend", "xy_m", "raw", "delta", "sent_delta")]
                                  + [metrics["error_m"][case], metrics["height_m"][case],
                                     env.tipped[case].float()]).detach())
        latest.clear()
        return result

    cartesian.align_with_armor, cartesian.protect_chassis, BoxEnv.step = capture_align, capture_protect, capture_step
    return frames


def write_focus(r4, folder, case, branch, frames):
    import numpy as np
    import torch
    import damping

    row, = [r for r in r4.read(folder / "evaluation.json")["cases"] if r["task"] == "Carry" and r["case"] == case]
    n = round(row["seconds"] * 50)
    values = torch.stack(frames).cpu().numpy()[:n]
    require(values.shape == (n, 8) and np.isfinite(values).all(), "Incomplete focus trajectory")
    blend, xy, raw, delta, sent_delta, error, height, tipped = values.T
    valid = (error < 0.02) & (height > 0.05) & (tipped == 0)
    edges = np.flatnonzero(np.diff(np.r_[False, valid, False])).reshape(-1, 2)
    longest = max((int(b-a) for a, b in edges), default=0)
    gate = (blend > 0) & (xy < damping.CONFIG["zero_damping_radius_m"])
    require(not row["armor_carry"] or longest >= 25, "Strict success without required hold")
    require(branch == "damped" or np.allclose(sent_delta, 0, atol=1e-6), "Control branch changed its drive")
    np.savez_compressed(folder / "focus_50hz.npz", blend=blend, xy_m=xy,
                        raw_drive_correction=raw, aligned_drive_delta=delta,
                        protected_drive_delta=sent_delta, error_m=error, height_m=height, tipped=tipped)
    r4.write(folder / "focus.json", dict(case=case, frames=n, strict=row["armor_carry"],
             longest_valid_frames=longest, near_and_blended_frames=int(gate.sum()),
             aligned_drive_changed_frames=int((abs(delta) > 1e-6).sum()),
             protected_drive_changed_frames=int((abs(sent_delta) > 1e-6).sum()),
             max_abs_protected_drive_delta=float(abs(sent_delta).max()),
             peak_abs_raw_drive_correction=float(abs(raw).max())))


def evaluate(r4, checkpoint, branch, split, folder):
    from exposure import Exposure

    if checkpoint.resolve() != r4.START.resolve():
        require(load_bound(r4, checkpoint) == branch, "Checkpoint assigned to wrong evaluator")
    else:
        require(sha(checkpoint) == r4.DIGEST, "Initial checkpoint digest mismatch")
    activate(branch)
    meter = Exposure(branch)
    meter.install()
    r4.write(folder / "runtime.json", runtime(branch))
    case = {"fixed": 14, "unseen": 47}.get(split)
    frames = trace_focus(branch, case) if case is not None else None
    # R4 applies the profile change at iter10, then reads the already changed profile at iter35.
    r4.evaluate_worker(checkpoint, "original" if branch == "original" else "slow", split, folder)
    meter.write_evaluation(folder / "exposure.json", r4.read(folder / "evaluation.json")["cases"])
    if frames is not None:
        write_focus(r4, folder, case, branch, frames)


def score(r4, parent, branch, checkpoint, splits, refs):
    from scoring import evaluate_branch

    iteration = FIRST if checkpoint == r4.START else r4.read(checkpoint.with_suffix(".runtime.json"))["iteration"]
    groups = evaluate_branch(r4, __file__, iteration, parent, branch, checkpoint, splits, refs)
    summary = {}
    for s, g in groups.items():
        summary[s] = dict(counts=g["counts"], strict_ids=sorted(
                i for i, row in g["cases"].items() if row["armor_carry"]))
        summary[s]["event_ids"] = {metric: sorted(i for i, row in g["cases"].items() if row[metric])
                                   for metric in ("armor_carry", "dropped", "chassis_touched", "endpoint_loaded")}
        summary[s]["exposure_file"] = str((parent / branch / s / "exposure.json").relative_to(OUT))
        if s in SPLITS:
            summary[s]["focus"] = r4.read(parent / branch / s / "focus.json")
    return summary


def compare(candidate, controls):
    checks = {}
    for split, group in candidate.items():
        for name, control in controls.items():
            checks[f"{split}_retains_{name}_successes"] = (
                set(control[split]["strict_ids"]) <= set(group["strict_ids"]))
        baseline = controls["slow"][split]["counts"]
        checks[f"{split}_airborne"] = group["counts"]["airborne"] >= baseline["airborne"]
        for metric in ("dropped", "chassis_touched", "endpoint_loaded"):
            checks[f"{split}_{metric}"] = group["counts"][metric] <= baseline[metric]
    return checks


def focus(scores):
    return (14 in scores["fixed"]["strict_ids"], 47 in scores["unseen"]["strict_ids"])


def learning_change(baseline, scores):
    changes = {}
    for split, before in baseline.items():
        after = scores[split]
        events = {}
        for metric, ids in before["event_ids"].items():
            old, new = set(ids), set(after["event_ids"][metric])
            events[metric] = dict(added=sorted(new - old), removed=sorted(old - new))
        changes[split] = dict(strict_gain=len(after["strict_ids"]) - len(before["strict_ids"]), events=events)
    return changes


def finish(r4, outcome, **fields):
    r4.progress("finished", outcome=outcome, **accounting(), **fields)
    r4.write(OUT / "finished.json", r4.read(OUT / "summary.json"))


def run(r4):
    import tacdex
    import torch

    require(r4.sha(r4.START) == r4.read(r4.REFERENCE / "experiment.json")["resume_sha256"] == r4.DIGEST,
            "Wrong starting checkpoint")
    state = r4.load_policy(r4.START)
    cfg = state["config"]
    require(state["iteration"] == FIRST and cfg["seed"] == 42 and cfg["num_envs"] == 512
            and cfg["ppo"]["num_steps_per_env"] == 24 and state["algorithm"]["optimizer_state_dict"]["state"],
            "Unexpected starting policy, optimizer or training configuration")
    refs = {s: R4_DIR / "frozen" / "original" / s for s in SPLITS}
    require(all((p / "replay.npz").is_file() for p in refs.values()), "Missing R4 reference scenarios")
    require(r4.read(R4_DIR / "summary.json")["stage"] == "finished", "Incomplete R4 reference")
    source = Path(tacdex.__file__).resolve().parent
    r4.write(OUT / "design.json", dict(
        version=VERSION, start=str(r4.START), start_sha256=r4.DIGEST, seed=42,
        num_envs=512, horizon=24, first_iteration=FIRST, final_iteration=FINAL,
        new_steps_per_trained_branch=512*24*(FINAL-FIRST), algorithm="PPO",
        milestone_iterations=MILESTONES, added_updates=[i-FIRST for i in MILESTONES],
        recipes={b: runtime(b) for b in (*CONTROLS, "damped")},
        torch_version=str(torch.__version__), python=sys.version, gpu=torch.cuda.get_device_name(),
        tacdex_sources={p.name: sha(p) for p in sorted(source.glob("*.py"))},
        audit_sha256=sha(Path("tests/audit_carry.py")),
        freeze_gate="Both control tradeoffs reproduced twice; damped succeeds on 14 and 47 twice; retains original and slow successes, no airborne loss or extra drops/chassis/wrist events versus slow.",
        verification="Previously examined verification split, used for regression.",
    ))
    r4.progress("starting", version=VERSION, job=os.environ["SLURM_JOB_ID"], **accounting())
    frozen = {}
    gates = {}
    for name, order in (("pair1", CONTROLS), ("pair2", tuple(reversed(CONTROLS)))):
        groups = {}
        for b in (*order, "damped"):
            groups[b] = score(r4, OUT / name, b, r4.START, SPLITS, refs)
        checks = compare(groups["damped"], {b: groups[b] for b in CONTROLS})
        checks.update(original_tradeoff=focus(groups["original"]) == (True, False),
                      slow_tradeoff=focus(groups["slow"]) == (False, True),
                      damped_both=all(focus(groups["damped"])))
        gates[name] = checks
        frozen[name] = groups
        r4.progress("frozen_pair_complete", frozen=frozen, freeze_checks=gates)
    baseline = {}
    for b in TRAIN_BRANCHES:
        baseline[b] = {**frozen["pair1"][b], **score(
            r4, OUT / "pretrain", b, r4.START, ("verification",), refs)}
        if b == "slow":
            refs["verification"] = OUT / "pretrain" / b / "verification"
    r4.progress("baselines_complete", pretrain=baseline)
    if not all(all(g.values()) for g in gates.values()):
        finish(r4, "frozen_gate_failed", trained=False)
        return

    # Keep both fits at identical budget and initialization. Only the runtime treatment differs.
    milestones, paths, exposure_files = {}, {}, {}
    parent = OUT / "trained"
    for branch in TRAIN_BRANCHES:
        folder = parent / branch / "train"
        folder.mkdir(parents=True)
        r4.progress("training", active_branch=branch, **accounting())
        r4.execute([__file__, "train", branch, folder], folder / "train.log")
        paths[branch], exposure_files[branch] = {}, {}
        for iteration in MILESTONES:
            checkpoint = folder / "checkpoints" / f"iter_{iteration:07d}.pt"
            require(load_bound(r4, checkpoint) == branch, "Trained artifact readback failed")
            key = str(iteration - FIRST)
            paths[branch][key] = str(checkpoint.relative_to(OUT))
            exposure_file = folder / f"exposure_{iteration:07d}.json"
            require(exposure_file.is_file(), "Missing training exposure")
            exposure_files[branch][key] = str(exposure_file.relative_to(OUT))
            scores = r4.read(OUT / f"plus_{key}" / branch / "scores.json")
            stage = milestones.setdefault(key, {})
            stage[branch] = dict(scores=scores, versus_frozen=learning_change(baseline[branch], scores))
            if branch == "damped":
                stage["difference_in_strict_gains"] = {
                    s: stage["damped"]["versus_frozen"][s]["strict_gain"] -
                       stage["slow"]["versus_frozen"][s]["strict_gain"] for s in scores}
            r4.progress("milestone_evaluated", milestones=milestones, checkpoints=paths,
                        training_exposure=exposure_files, **accounting())
    trained = {b: milestones[str(FINAL-FIRST)][b]["scores"] for b in TRAIN_BRANCHES}
    post = compare(trained["damped"], {"slow": trained["slow"]})
    post["damped_both"] = all(focus(trained["damped"]))
    for split in SPLITS:
        retained = set(frozen["pair1"]["damped"][split]["strict_ids"]) | set(frozen["pair2"]["damped"][split]["strict_ids"])
        post[f"{split}_retains_frozen_successes"] = retained <= set(trained["damped"][split]["strict_ids"])
    post["verification_gains_vs_trained_slow"] = (
        trained["damped"]["verification"]["counts"]["armor_carry"] > trained["slow"]["verification"]["counts"]["armor_carry"])
    finish(r4, "paired_training_complete", trained=True, active_branch=None, trained_scores=trained,
           trained_checks=post, trained_candidate_passed=all(post.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("status")
    t = commands.add_parser("train")
    t.add_argument("branch", choices=TRAIN_BRANCHES)
    t.add_argument("folder", type=Path)
    e = commands.add_parser("evaluate")
    e.add_argument("checkpoint", type=Path)
    e.add_argument("branch", choices=(*CONTROLS, "damped"))
    e.add_argument("split", choices=(*SPLITS, "verification"))
    e.add_argument("folder", type=Path)
    replay = commands.add_parser("replay")
    replay.add_argument("checkpoint", type=Path)
    replay.add_argument("split", choices=(*SPLITS, "verification"))
    replay.add_argument("folder", type=Path)
    a = parser.parse_args()
    if a.command == "status":
        update_status()
        return
    r4 = load_r4()
    if a.command == "evaluate":
        evaluate(r4, a.checkpoint, a.branch, a.split, a.folder)
    elif a.command == "train":
        train(r4, a.branch, a.folder)
    elif a.command == "replay":
        branch = load_bound(r4, a.checkpoint)
        a.folder.mkdir(parents=True, exist_ok=False)
        evaluate(r4, a.checkpoint, branch, a.split, a.folder)
        r4.execute(["tests/audit_carry.py", a.folder], a.folder / "audit.json")
    else:
        try:
            run(r4)
        except BaseException as exc:
            r4.progress("failed", error=f"{type(exc).__name__}: {exc}", **accounting())
            raise


if __name__ == "__main__":
    main()
