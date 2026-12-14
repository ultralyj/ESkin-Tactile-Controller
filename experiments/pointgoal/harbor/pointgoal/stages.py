"""GPU sub-process entry points. A failed stage never publishes its completion file."""
import argparse
import gc
import time
from pathlib import Path

import torch

from .core import build, load, save, read, sha, tick, update, train, write_json, TIERS
from .demos import collect, imitate
from .evaluation import evaluate
from .student import student_config


def sample(folder, checkpoint, seed, attempts, n):
    env, alg = build("teacher", n, seed + 301, False)
    alg.get_policy().load_state_dict(load(checkpoint))
    start = tick()
    ds, stats = collect(env, alg.get_policy(), attempts, seed + 8010)
    duration = tick() - start
    stats.update(seconds=duration, checkpoint=sha(checkpoint))
    if ds is None:
        write_json(folder / "insufficient.json", stats)
        raise RuntimeError("No valid teacher movement. Scaling stopped.")
    stats["skin_nonzero"] = int((ds[:, -58:-16].abs().sum(1) > 0).sum())
    if folder.name == "pilot" and not stats["skin_nonzero"]:
        raise RuntimeError("No arm sensor response in pilot demonstrations")
    save(folder / "examples.pt", ds)
    write_json(folder / "demos.json", stats)


def clone(folder, seed, batches, pilot=False):
    # Small fixed env only supplies the robot limits and the observation contract.
    env, alg = build("student", 16, seed)
    dataset = load(folder / "examples.pt")
    start = tick()
    metrics = imitate(alg, dataset, batches, seed)
    metrics["seconds"] = tick() - start
    save(folder / "bc.pt", alg.get_policy().state_dict())
    metrics.update(seed=seed, checkpoint=sha(folder / "bc.pt"))
    if pilot:
        obs = env.get_observations()
        delta = (alg.get_policy()(obs) - alg.get_policy()(obs)).abs().max().item()
        if delta > 1e-6:
            raise RuntimeError("Student evaluation is stochastic")
        alg.get_policy().load_state_dict(load(folder / "bc.pt"))
        alg.train_mode()
        metrics["pilot_ppo"] = update(env, alg)
        save(folder / "pilot_student.pt", alg.get_policy().state_dict())
    write_json(folder / "bc.json", metrics)


def test(folder, role, n, paths, split, steps=1000):
    kind = "cylinder" if split == "cylinder" else "box"
    env, alg = build(role, n, 737, False, kind)
    alg.eval_mode()
    actor = alg.get_policy()
    for label, path in paths.items():
        output = folder / f"{label}-{split}.json"
        if output.exists() and read(output)["checkpoint"] == sha(path):
            continue
        actor.load_state_dict(load(path))
        replay = folder / f"{label}-{split}.npz" if label in ("student", "pilot") else None
        start = tick()
        rows = evaluate(env, actor, split, replay, steps)
        seconds = tick() - start
        if min(r["initial_error_m"] for r in rows) < .02:
            raise ValueError("A trivial target was included")
        write_json(output, dict(seconds=seconds, rows=rows, checkpoint=sha(path)))
        print(label, split, seconds, sum(r["success"] for r in rows), len(rows), flush=True)


def release():
    gc.collect()
    torch.cuda.empty_cache()


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument("stage")
    cli.add_argument("seed", type=int, nargs="?", default=101)
    cli.add_argument("tier", nargs="?", default="S")
    args = cli.parse_args()
    root, stage, seed, tier = args.root, args.stage, args.seed, args.tier
    folder = root / str(seed)
    sub = folder / tier
    pilot = root / "pilot"
    if stage.startswith("pilot"):
        pilot.mkdir(exist_ok=True)
        if stage == "pilot_teacher":
            train(pilot / "teacher", "teacher", 71, 64, [1, 2])
        if stage == "pilot_sample":
            sample(pilot, pilot / "teacher/2.pt", 71, 96, 96)
        if stage == "pilot_bc":
            clone(pilot, 71, 256, True)
        if stage == "pilot_eval":
            test(pilot, "student", 96, {"pilot": pilot / "pilot_student.pt"}, "dev")
        return
    budget = read(root / "budget.json")
    factor = TIERS[tier]
    marks = [budget["teacher_updates"]*f for f in TIERS.values()]
    parent = folder / "teacher"
    if stage == "teacher":
        train(parent, "teacher", seed, budget["teacher_n"], marks)
    elif stage == "choose":
        paths = {str(k): parent / f"{k}.pt" for k in [0]+marks}
        test(parent, "teacher", 96, paths, "dev")

        def rank(step):
            rows = read(parent / f"{step}-dev.json")["rows"]
            return (sum(r["success"] for r in rows), -sum(r["min_error_m"] for r in rows), -step)

        chosen = {key: max([0]+marks[:i+1], key=rank) for i, key in enumerate(TIERS)}
        test(parent, "teacher", 96, paths, "test")
        write_json(parent / "choice.json", chosen)
    elif stage == "sample":
        step = read(parent / "choice.json")[tier]
        sample(sub, parent / f"{step}.pt", seed, budget["attempts"]*factor, budget["sample_n"])
    elif stage == "bc":
        clone(sub, seed, budget["bc_batches"]*factor)
    elif stage == "student":
        count = budget["student_updates"]*factor
        write_json(sub / "student_config.json", student_config(budget["student_n"]))
        train(sub / "ppo", "student", seed, budget["student_n"], [count], sub / "bc.pt")
    elif stage == "eval":
        count = budget["student_updates"]*factor
        paths = dict(bc=sub / "bc.pt", student=sub / f"ppo/{count}.pt")
        for split, n in (("test", 96), ("size", 48), ("swap", 24), ("wrong", 24), ("cylinder", 48)):
            test(sub, "student", n, paths, split)
            release()
    else:
        raise ValueError(stage)


if __name__ == "__main__":
    main()
