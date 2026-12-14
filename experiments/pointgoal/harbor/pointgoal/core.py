"""PointGoal 2.1 training primitives, isolated from the old carry scorer."""
import hashlib
import json
import time
from pathlib import Path

import torch

from harbor.phase1.engine import algorithm, initialize, new_config, seed_all
from harbor.phase1.run import sha, STARTS, write_json
from . import VERSION
from .environment import PointEnv
from .student import new_student, HORIZON

ROOT = Path(__file__).resolve().parents[2]
PARENT = ROOT.parent / "eskin-l40-v1/runs/round3-ab-25545/A/train/checkpoints/iter_0000035.pt"
TIERS = {"S": 1, "M": 2, "L": 4}
SEEDS = (101, 202)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest():
    h = hashlib.sha256()
    for folder in (ROOT / "tacdex", ROOT / "harbor/phase1", Path(__file__).parent):
        for file in sorted(folder.glob("*.py")):
            if not file.name.startswith("test_") and file.name not in {"report.py", "run.py"}:
                h.update(file.name.encode())
                h.update(file.read_bytes())
    h.update(sha(PARENT).encode())
    return h.hexdigest()


def save(path, data):
    temp = path.with_suffix(".part")
    torch.save(data, temp)
    temp.replace(path)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def build(role, n, seed, train=True, kind="box"):
    if STARTS.get(sha(PARENT)) != 35:
        raise ValueError("Wrong initial checkpoint")
    src = load(PARENT)
    seed_all(seed)
    env = PointEnv(n, seed, src["config"], role=role, kind=kind, training=train)
    if role == "teacher":
        cfg = new_config(src, n, seed, "D")["ppo"]
        for part in ("actor", "critic"):
            cfg[part]["class_name"] = "harbor.phase1.engine:TeacherModel"
        alg = algorithm(env, cfg)
        initialize(alg, src, env)
    else:
        alg = new_student(env, seed)
    return env, alg


def tick():
    torch.cuda.synchronize()
    return time.perf_counter()


def memory():
    free, total = torch.cuda.mem_get_info()
    return dict(gpu_used_mib=round((total-free)/2**20), free_mib=round(free/2**20),
                torch_peak_mib=round(torch.cuda.max_memory_allocated()/2**20))


def update(env, alg):
    start = tick()
    obs = env.get_observations()
    stats = []
    with torch.inference_mode():
        for _ in range(HORIZON):
            action = alg.act(obs)
            obs, reward, done, extra = env.step(action)
            alg.process_env_step(obs, reward, done, extra)
            err = extra["metrics"]["error_m"]
            stats.append(torch.stack((reward.sum(), done.sum(), (err < .02).sum(), err.sum())))
        alg.compute_returns(obs)
    mid = tick()
    losses = alg.update()
    seconds = tick() - start
    if (env.p.history_t.any() or not torch.isfinite(env.p.q).all()
            or not all(torch.isfinite(p).all() for p in alg.get_policy().parameters())):
        raise RuntimeError("Invalid physics or nonfinite parameters")
    total = env.num_envs * HORIZON
    reward, ended, success, err = torch.stack(stats).sum(0).tolist()
    row = dict(seconds=seconds, rollout_s=mid-start, steps_per_s=total/seconds,
               reward=reward/total, episodes=int(ended), reached=int(success),
               mean_error_m=err/total, lr=alg.learning_rate,
               losses={k: float(v) for k, v in losses.items()}, **memory())
    json.dumps(row, allow_nan=False)
    return row


def train(folder, role, seed, n, marks, bc=None):
    """Do not interrupt the teacher rollout or reseed at the S/M boundaries."""
    folder.mkdir(exist_ok=True, parents=True)
    latest = folder / "latest.pt"
    env, alg = build(role, n, seed)
    if bc is not None:
        alg.get_policy().load_state_dict(load(bc))
    fingerprint = digest()
    spec = dict(code=fingerprint, role=role, seed=seed, marks=marks, n=n,
                initial=sha(bc if bc is not None else PARENT), version=VERSION)
    first, elapsed = 0, 0.
    if latest.exists():
        state = load(latest)
        if state["spec"] != spec:
            raise ValueError("Checkpoint mismatch")
        alg.load(state["algorithm"], load_cfg=None, strict=True)
        first, elapsed = state["step"], state["elapsed"]
        torch.set_rng_state(state["cpu"])
        torch.cuda.set_rng_state(state["gpu"])
        env.rng.set_state(state["env"])
        env.reset(env.ids)
    alg.train_mode()

    def pin(step):
        save(folder / f"{step}.pt", alg.get_policy().state_dict())
        write_json(folder / f"{step}.json", dict(step=step, seconds=elapsed,
                                                env_steps=step*n*HORIZON, **spec))

    if not first:
        pin(0)
    with (folder / "train.jsonl").open("a", encoding="utf8") as log:
        if latest.exists():
            print(json.dumps(dict(resume=first, fresh_worlds=True)), file=log, flush=True)
        for step in range(first + 1, max(marks) + 1):
            row = update(env, alg)
            elapsed += row["seconds"]
            print(json.dumps(dict(step=step, cumulative_s=elapsed, **row)), file=log, flush=True)
            if step in marks:
                pin(step)
            if step in marks or step % 25 == 0:
                save(latest, dict(algorithm=alg.save(), spec=spec, step=step, elapsed=elapsed,
                                  cpu=torch.get_rng_state(), gpu=torch.cuda.get_rng_state(),
                                  env=env.rng.get_state()))
                print(role, seed, step, round(elapsed, 2), row["steps_per_s"], flush=True)
    write_json(folder / "done.json", dict(**spec, seconds=elapsed, steps=max(marks)))


def benchmark(role, n, destination):
    env, alg = build(role, n, 71)
    alg.train_mode()
    update(env, alg)
    results = [update(env, alg) for _ in range(3)]
    rate = 3*n*HORIZON/sum(x["seconds"] for x in results)
    record = dict(n=n, role=role, rate=rate, rows=results, gpu=torch.cuda.get_device_name(),
                  free_mib=min(x["free_mib"] for x in results))
    write_json(destination, record)
    print("BENCHMARK", role, n, round(rate), record["free_mib"], flush=True)


if __name__ == "__main__":
    import sys
    benchmark(sys.argv[1], int(sys.argv[2]), Path(sys.argv[3]))
