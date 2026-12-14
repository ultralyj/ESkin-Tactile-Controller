"""L40 Phase 1 v1.0. One uninterrupted PPO run, followed by offline evaluation."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import time

import torch

from . import manifest_sha256
from .engine import (BASE_SCALE, HORIZON, algorithm, initialize, make_env,
                     new_config, seed_all, wheel_effect)

STARTS = {
    "44316227676bae2b133e7e5606d0b1611a6bd14a7d1ce812e4e4f7e27d59fe1d": 10,
    "ee2fc2f0ef10591358c6eaac2b774c4571f460987302d39e5cda8cf432e5b4de": 35,
}
MILESTONES = (0, 250, 500, 1000, 1500)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def save(folder, alg, env, config, recipe, step):
    # Write the pinned file first, then publish latest. A partial write is never resumed.
    state = dict(algorithm=alg.save(), config=config, phase1=dict(recipe, step=step),
                 resume_steps=env.resume_steps,
                 iteration=recipe["parent_iteration"] + step,
                 rng=dict(cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(),
                          env=env.rng.get_state()))
    temp = folder / "pending.tmp"
    torch.save(state, temp)
    if step in recipe["milestones"]:
        pinned = folder / f"step_{step:04d}.pt"
        temp.replace(pinned)
        shutil.copyfile(pinned, temp)
    temp.replace(folder / "latest.pt")


def resume_state(path, folder, recipe):
    state = torch.load(path, map_location="cpu", weights_only=True)
    meta = state["phase1"]
    step = meta["step"]
    if (meta != dict(recipe, step=step) or not 0 <= step <= recipe["milestones"][-1]
            or state["iteration"] != recipe["parent_iteration"] + step):
        raise ValueError("Resume requires the same experiment, source, group, seed and budget")
    for m in recipe["milestones"]:
        if m <= step:
            src = path.parent / f"step_{m:04d}.pt"
            prior = torch.load(src, map_location="cpu", weights_only=True)
            if prior["phase1"] != dict(recipe, step=m):
                raise ValueError("Inconsistent pinned checkpoint")
            shutil.copyfile(src, folder / src.name)
    shutil.copyfile(path, folder / "latest.pt")
    return state


def update(alg, env, obs):
    torch.cuda.synchronize()
    started = time.perf_counter()
    rows = []
    counts = {}
    with torch.inference_mode():
        for _ in range(HORIZON):
            action = alg.act(obs)
            actor = alg.get_policy()
            changed = wheel_effect(env, action, actor)
            late = env.episode_length_buf >= 600
            obs, reward, done, extra = env.step(action)
            alg.process_env_step(obs, reward, done, extra)
            m = extra["metrics"]
            rows.append(torch.stack((
                reward.sum(), done.sum(), extra["time_outs"].sum(), late.sum(),
                m["lifted_fraction"].sum(), (env.streak > 0).sum(), changed.sum(),
                (actor.raw_delta.abs().amax(1) > 1e-6).sum(),
                (actor.raw_delta.abs().amax(1) > .95 * BASE_SCALE).sum(),
                torch.isfinite(obs["teacher"]).all().float(),
            )))
            for key in ("held", "dropped", "lifted", "armor_lifted", "chassis_touched",
                        "endpoint_touched", "tipped"):
                if key in extra.get("episodes", {}):
                    counts[key] = counts.get(key, 0) + extra["episodes"][key].sum()
        alg.compute_returns(obs)
    totals = torch.stack(rows).sum(0).tolist()
    if (totals[-1] != HORIZON or env.p.history_t.any() or
            not torch.isfinite(env.p.q).all() or not torch.isfinite(reward).all()):
        raise RuntimeError("Nonfinite physics, teacher signal or contact overflow")
    mid = time.perf_counter()
    losses = alg.update()
    torch.cuda.synchronize()
    end = time.perf_counter()
    n = env.num_envs * HORIZON
    return obs, dict(
        steps_per_s=n / (end - started), rollout_s=mid - started, update_s=end - mid,
        reward=totals[0] / n, episodes=int(totals[1]), timeouts=int(totals[2]),
        after_12s_frames=int(totals[3]), airborne_frames=int(totals[4]),
        in_goal_frames=int(totals[5]), effective_wheel_frames=int(totals[6]),
        raw_drive_frames=int(totals[7]), saturated_drive_frames=int(totals[8]),
        episode_counts={k: int(v) for k, v in counts.items()},
        losses={k: float(v) for k, v in losses.items()}, learning_rate=alg.learning_rate,
        peak_gib=torch.cuda.max_memory_allocated() / 2**30,
    )


def train(args):
    stopped = []
    for sig in (signal.SIGTERM, getattr(signal, "SIGUSR1", None)):
        if sig is not None:
            signal.signal(sig, lambda number, frame: stopped.append(number))
    digest = sha(args.start)
    if digest not in STARTS:
        raise ValueError("Unrecognized parent checkpoint")
    src = torch.load(args.start, map_location="cpu", weights_only=True)
    if src["iteration"] != STARTS[digest]:
        raise ValueError("Parent iteration mismatch")
    out = args.out
    n = 8 if args.smoke else 512
    milestones = [0, 1, 2] if args.smoke else list(MILESTONES)
    recipe = dict(version="1.0", start_sha256=digest, manifest_sha256=manifest_sha256(),
                  parent_iteration=src["iteration"],
                  seed=args.seed, group=args.group, base_scale=BASE_SCALE if args.group in "BD" else 0.,
                  privileged=args.group in "CD", num_envs=n, horizon=HORIZON,
                  smoke=args.smoke, milestones=milestones)
    folder = out / "checkpoints"
    folder.mkdir(parents=True, exist_ok=False)
    resumed = resume_state(args.resume, folder, recipe) if args.resume else None
    seed_all(args.seed)
    config = new_config(src, n, args.seed, args.group)
    env = make_env(src["config"], n, args.seed, args.group, True)
    config["env"] = env.cfg
    alg = algorithm(env, config["ppo"])
    initialize(alg, src, env)
    first = 0
    env.resume_steps = []
    if resumed:
        if resumed["config"] != config:
            raise ValueError("Resume configuration mismatch")
        first = resumed["phase1"]["step"]
        env.resume_steps = resumed["resume_steps"] + [first]
        alg.load(resumed["algorithm"], load_cfg=None, strict=True)
        torch.set_rng_state(resumed["rng"]["cpu"])
        torch.cuda.set_rng_state(resumed["rng"]["cuda"])
        env.rng.set_state(resumed["rng"]["env"])
        env.reset(env.ids)  # Start fresh worlds, never reuse an old episode prefix.
    else:
        save(folder, alg, env, config, recipe, first)
    alg.train_mode()
    obs = env.get_observations()
    write_json(out / "config.json", dict(
        **config, phase1=recipe, gpu=torch.cuda.get_device_name(),
        source=str(args.start), resume=str(args.resume) if resumed else None,
        resume_sha256=sha(args.resume) if resumed else None, worlds_reset=True,
        optimizer="restored" if resumed else "fresh", start_step=first,
        slurm_job_id=os.environ.get("SLURM_JOB_ID"), resume_steps=env.resume_steps,
    ))
    started = time.perf_counter()
    step = first
    seconds = 0.
    with (out / "metrics.jsonl").open("x", encoding="utf-8") as log:
        while step < milestones[-1] and not stopped:
            obs, row = update(alg, env, obs)
            step += 1
            seconds += row["rollout_s"] + row["update_s"]
            row.update(step=step, iteration=step + src["iteration"], env_steps=step * n * HORIZON)
            line = json.dumps(row, allow_nan=False)
            print(line, file=log, flush=True)
            if step in milestones or step % 50 == 0:
                save(folder, alg, env, config, recipe, step)
            if args.smoke or step % 25 == 0:
                print(line, flush=True)
            if args.pause_after == step:
                stopped.append(0)
    complete = step == milestones[-1]
    if not complete:
        save(folder, alg, env, config, recipe, step)
    result = dict(**recipe, complete=complete, step=step, updates_this_job=step-first,
                  iteration=step + src["iteration"], environment_steps=step*n*HORIZON,
                  training_seconds=seconds, elapsed_s=time.perf_counter() - started,
                  latest_sha256=sha(folder / "latest.pt"), signals=stopped,
                  resume_steps=env.resume_steps)
    write_json(out / "result.json", result)
    print("PHASE1_TRAIN", json.dumps(result), flush=True)
    return 0 if complete else 75


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "evaluate"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true", help="8 envs, 2 updates; invalid for comparison")
    parser.add_argument("--start", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--group", choices=list("ABCD"))
    parser.add_argument("--seed", type=int, choices=[101, 202, 303])
    parser.add_argument("--pause-after", type=int, choices=[1], help="smoke only: exercise USR1 path")
    args = parser.parse_args()
    if args.mode == "evaluate":
        from .evaluation import evaluate
        evaluate(args.out, smoke=args.smoke)
        return 0
    if not all((args.start, args.group, args.seed)) or (args.pause_after and not args.smoke):
        parser.error("train requires --start --group --seed; --pause-after requires --smoke")
    return train(args)


if __name__ == "__main__":
    raise SystemExit(main())
