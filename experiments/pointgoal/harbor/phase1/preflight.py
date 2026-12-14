"""Phase 1 v1.0. Disposable GPU capacity test. Does not produce training checkpoints."""

import argparse
import json
from pathlib import Path

import torch

from .engine import algorithm, initialize, make_env, new_config, seed_all
from .evaluation import _finish, _rollout
from .run import STARTS, sha, update, write_json


def preflight(source, out, mode):
    out.mkdir(parents=True, exist_ok=False)
    digest = sha(source)
    if digest not in STARTS:
        raise ValueError("Unknown start")
    src = torch.load(source, map_location="cpu", weights_only=True)
    seed_all(101)
    training = mode == "train"
    n = 512 if training else 160
    env = make_env(src["config"], n, 101, "D", training)
    alg = algorithm(env, new_config(src, n, 101, "D")["ppo"])
    initialize(alg, src, env)
    identity = dict(version="1.0", start_sha256=digest, mode=mode, valid_for_comparison=False)
    if training:
        alg.train_mode()
        obs = env.get_observations()
        rows = []
        for _ in range(2):
            obs, row = update(alg, env, obs)
            rows.append(row)
        if rows[0]["effective_wheel_frames"] or not rows[1]["effective_wheel_frames"]:
            raise RuntimeError("Expected zero then nonzero effective base residual")
        result = dict(**identity, updates=rows, num_envs=n)
    else:
        alg.eval_mode()
        data, tasks = _rollout(env, alg.get_policy(), False)
        counts = _finish(out, data, tasks, identity)
        result = dict(**identity, counts=counts, num_envs=n)
    write_json(out / "preflight.json", result)
    print("PREFLIGHT", json.dumps(result))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=["train", "evaluate"])
    cli.add_argument("--start", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    preflight(args.start, args.out, args.mode)
