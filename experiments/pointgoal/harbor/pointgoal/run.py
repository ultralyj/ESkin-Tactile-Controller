"""TacDex v2.1: one local eight-hour run. Use a fresh output directory per experiment."""
import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import subprocess
import sys
import time
import traceback

from .core import ROOT, VERSION, HORIZON, TIERS, SEEDS, read, write_json, digest, sha, PARENT


def stamp(value):
    return datetime.fromtimestamp(value).astimezone().isoformat(timespec="seconds")


def calibrate(root, remaining):
    """Lock actual work units before any comparisons. Include unsuccessful attempts."""
    probe = root / "pilot"
    sampler = read(probe / "demos.json")
    bc = read(probe / "bc.json")
    evaluation = read(probe / "pilot-dev.json")
    if (not sampler["valid"] or not sampler["skin_nonzero"] or len(evaluation["rows"]) != 96
            or "pilot_ppo" not in bc):
        raise RuntimeError("Incomplete sensor-to-action pilot")
    choices = {}
    rows = []
    for role in ("teacher", "student"):
        for n in (64, 128, 256, 512):
            path = root / "bench" / f"{role}-{n}.json"
            if path.is_file():
                r = read(path)
                if (r["n"] != n or r["role"] != role or r["rate"] <= 0
                        or not math.isfinite(r["rate"])):
                    raise ValueError(f"Invalid benchmark {path}")
                rows.append({key: r[key] for key in ("role", "n", "rate", "free_mib")})
        choices[role] = max((r for r in rows if r["role"] == role and r["free_mib"] > 768),
                            key=lambda r: r["rate"])
    # Reserve eight teacher and thirty student evaluations per seed. Account for
    # starts, compression, checkpointing and time drift separately from training.
    demo_s = sampler["seconds"]
    eval_s = evaluation["seconds"]
    reserve = 1500 + (16 * demo_s + 60 * eval_s) * 1.25
    teacher_s = HORIZON * choices["teacher"]["n"] / choices["teacher"]["rate"]
    student_s = HORIZON * choices["student"]["n"] / choices["student"]["rate"]
    batch_s = bc["seconds"] / bc["batches"]
    # Cap repeated passes over a small dataset; transfer unused BC time to teacher.
    epoch_cap = max(128, math.ceil(40 * sampler["samples"] / 256))
    for seconds in range(1500, 119, -15):
        blocks = max(1, round(seconds * .15 / demo_s))
        batches = max(1, min(blocks * epoch_cap, round(seconds * .05 / batch_s)))
        stu = max(1, round(seconds * .25 / student_s))
        teach = math.floor((seconds - blocks*demo_s - batches*batch_s - stu*student_s) / teacher_s)
        if teach < 2 or stu < 2:
            continue
        costs = [teach*teacher_s, blocks*demo_s, batches*batch_s, stu*student_s]
        # Two independent seeds; only the longest teacher prefix is actually trained.
        total = 8*costs[0] + 14*sum(costs[1:])
        if total * 1.15 + reserve <= remaining:
            return dict(version=VERSION, code=digest(), parent_sha256=sha(PARENT), seeds=list(SEEDS),
                        units=list(TIERS.values()), teacher_n=choices["teacher"]["n"],
                        student_n=choices["student"]["n"], sample_n=sampler["attempts"],
                        attempts=blocks*sampler["attempts"], teacher_updates=teach,
                        student_updates=stu, bc_batches=batches, bench=rows,
                        order=["teacher", "collect", "bc", "student"], estimate_pct=[55,15,5,25],
                        calibrated_pct=[round(100*x/sum(costs), 2) for x in costs],
                        unit_seconds=costs, actual_training_estimate_s=total,
                        independent_training_estimate_s=14*sum(costs), reserve_s=reserve,
                        student_eval_s=eval_s, demo_batch_s=demo_s, bc_batch_s=batch_s,
                        pilot_samples=sampler["samples"], bc_batches_cap_per_block=epoch_cap)
    raise RuntimeError("Not enough time for three comparable allocations and evaluation")


def scores(root, seed, tier, budget):
    parent = root / str(seed) / "teacher"
    folder = parent.parent / tier
    selected = read(parent / "choice.json")[tier]
    current = budget["teacher_updates"]*TIERS[tier]
    stats = read(folder / "demos.json")
    splits = ("test", "size", "cylinder", "swap", "wrong")
    t_info = read(parent / f"{current}.json")
    student = read(folder / "ppo/done.json")
    if stats["checkpoint"] != sha(parent / f"{selected}.pt"):
        raise ValueError("Wrong teacher for the selected tier")
    result = dict(version=VERSION, seed=seed, tier=tier, teacher_step=selected, raw_step=current,
                  teacher_s=t_info["seconds"], collect_s=stats["seconds"],
                  bc_s=read(folder / "bc.json")["seconds"], student_s=student["seconds"],
                  teacher_env_steps=t_info["env_steps"], student_env_steps=student["steps"]*student["n"]*HORIZON,
                  demos=stats, teacher={"test": read(parent / f"{selected}-test.json")["rows"]},
                  teacher_raw={"test": read(parent / f"{current}-test.json")["rows"]})
    for role in ("student", "bc"):
        result[role] = {s: read(folder / f"{role}-{s}.json")["rows"] for s in splits}
    write_json(folder / "scores.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    started = time.time()
    # Count elapsed calibration time as part of the eight-hour wall-clock cap.
    begin = getattr(root.stat(), "st_birthtime", None)
    if begin is None:
        begin = min(f.stat().st_mtime for f in (root / "bench").glob("*.json"))
    if args.plan_only:
        print(json.dumps(calibrate(root, begin + 28800 - started), indent=2))
        return
    lock = root / "experiment.json"
    if args.resume:
        spec = read(lock)
        if spec["code"] != digest() or sha(root / "budget.json") != spec["budget_sha256"]:
            raise ValueError("Code or budget changed since launch")
        budget = read(root / "budget.json")
    else:
        if lock.exists() or any((root / str(s)).exists() for s in SEEDS):
            raise FileExistsError("Run already exists. Use --resume only after the old runner exits.")
        budget = calibrate(root, begin + 28800 - started)
        write_json(root / "budget.json", budget)
        spec = dict(start=stamp(started), calibration=stamp(begin), deadline=begin + 28800,
                    cutoff=stamp(begin + 28800), code=budget["code"], budget_sha256=sha(root / "budget.json"))
        with lock.open("x", encoding="utf8") as f:
            json.dump(spec, f, indent=2)
    print("LOCKED", json.dumps(budget), flush=True)
    current = {}

    def status(state, **kw):
        write_json(root / "status.json", dict(state=state, time=stamp(time.time()), **spec, **current, **kw))

    def run(stage, target, seed, tier="S"):
        if target.is_file():
            return
        if digest() != spec["code"]:
            raise RuntimeError("Source changed since launch")
        target.parent.mkdir(parents=True, exist_ok=True)
        current.update(seed=seed, stage=stage, tier=tier if stage not in ("teacher","choose") else "all")
        status("running")
        remaining = spec["deadline"] - time.time()
        if remaining < 10:
            raise TimeoutError("Experiment time exhausted")
        log = target.parent / f"{stage}.log"
        print(stamp(time.time()), current, flush=True)
        before = time.time()
        with log.open("a", encoding="utf8") as f:
            subprocess.run([sys.executable, "-u", "-m", "harbor.pointgoal.stages",
                            str(root), stage, str(seed), tier], cwd=ROOT, check=True,
                           stdout=f, stderr=subprocess.STDOUT, timeout=remaining)
        if not target.is_file():
            raise FileNotFoundError(target)
        with (root / "timings.jsonl").open("a", encoding="utf8") as f:
            print(json.dumps(dict(**current, wall_s=time.time()-before)), file=f)

    try:
        for seed in SEEDS:
            parent = root / str(seed) / "teacher"
            run("teacher", parent / "done.json", seed)
            run("choose", parent / "choice.json", seed)
        for tier in TIERS:
            for seed in SEEDS:
                folder = root / str(seed) / tier
                run("sample", folder / "demos.json", seed, tier)
                run("bc", folder / "bc.json", seed, tier)
                run("student", folder / "ppo/done.json", seed, tier)
                run("eval", folder / "student-cylinder.json", seed, tier)
                scores(root, seed, tier, budget)
                from .report import report
                report(root)
        status("completed")
    except BaseException as error:
        status("incomplete", error=str(error))
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
