"""Teacher v2.2.1. Fresh paired trials with frozen, output-only or full planner gradients."""
import copy
import gc
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

from harbor.pointgoal import evaluation
from harbor.pointgoal.core import PARENT, HORIZON, save, sha, tick, update, write_json
from tacdex.cartesian import protect_chassis
from tacdex.model import action_targets
from tacdex.physics import Physics
from .limiter import servo, describe
from .pilot import summarize
from .model import build
from .planner_update import configure, LR_RATIO

SEEDS = (303, 404)
N, UPDATES, CASES, DEV = 64, 48, 96, 221217
MODES = ("frozen", "heads", "full")


class ReplacePlanner:
    """Only the planner is restored to its initial weights in the one-step shadow."""
    def __init__(self, env, policy, initial):
        self.env = env
        self.restored = copy.deepcopy(policy).eval()
        self.restored.planner.load_state_dict(initial)
        self.trace = []

    def __getattr__(self, key):
        return getattr(self.env, key)

    def step(self, action):
        p = self.env.p
        obs = self.env.get_observations()
        alternative = self.restored(obs)
        safe = protect_chassis(alternative.clamp(-1, 1), obs["grasp_adjust"])
        alt = SimpleNamespace(targets=torch.empty_like(p.targets), ctrl=torch.empty_like(p.ctrl[:, :2]))
        Physics.command(alt, *action_targets(safe, self.ready, p.limits))
        arms = servo(p.ctrl[:, 2:].clone(), alt.targets, p.rates)
        result = self.env.step(action)
        self.trace.append(torch.cat((p.ctrl[:, 2:]-arms, p.ctrl[:, :2]-alt.ctrl), 1))
        return result


def changes(actor, initial):
    diff = {}
    for key, value in actor.planner.named_parameters():
        delta = (value.detach()-initial[key]).abs()
        if not value.requires_grad and delta.count_nonzero():
            raise RuntimeError(f"Frozen parameter changed: {key}")
        diff[key] = dict(trainable=value.requires_grad, n=value.numel(),
                         changed=int(delta.count_nonzero()), maximum=float(delta.max()))
    return diff


def main(root, resume=False):
    root.mkdir(parents=True, exist_ok=resume)
    start = time.perf_counter()
    spec = dict(version="2.2.1", seeds=SEEDS, n=N, updates=UPDATES, horizon=HORIZON,
                modes=MODES, cases=CASES, dev=DEV, template="C", parent=sha(PARENT),
                planner_ratio=LR_RATIO, device=torch.cuda.get_device_name(),
                sources={p.name: sha(p) for p in Path(__file__).parent.glob("*.py")})
    if resume:
        prev = json.loads((root / "spec.json").read_text(encoding="utf8"))
        for k, val in json.loads(json.dumps(spec)).items():
            if k != "sources" and prev[k] != val:
                raise ValueError(f"Resume mismatch: {k}")
        for k in ("model.py", "signals.py", "planner_update.py", "limiter.py"):
            assert spec["sources"][k] == prev["sources"][k]
        write_json(root / "resume-spec.json", spec)
    else:
        write_json(root / "spec.json", spec)
    evaluation.SEEDS["dev"] = DEV
    bench, initial_alg, _ = build(CASES, DEV, "C", False)
    parent = initial_alg.get_policy().eval()
    initial = parent.planner.state_dict()
    summaries = json.loads((root / "summary.json").read_text(encoding="utf8")) if resume else {}
    offset = max((s["elapsed_s"] for s in summaries.values()), default=0.)

    def evaluate(name, actor):
        t = tick()
        # Rebuild from policy weights only. PPO caches non-leaf distribution tensors.
        clean = copy.deepcopy(parent).eval()
        clean.load_state_dict(actor.state_dict(), strict=True)
        actor = clean
        replay = root / (name+".npz")
        monitor = ReplacePlanner(bench, actor, initial)
        rows = evaluation.evaluate(monitor, actor, "dev", replay)
        write_json(root / (name+".json"), rows)
        result = {k: summarize([r for r in rows if k == "all" or r["task"] == k])
                  for k in ("all", "Lift", "Air", "Ground")}
        d = torch.stack(monitor.trace).cpu().numpy()
        with np.load(replay) as data:
            valid = np.arange(len(d))[:, None] < data["steps"][None]
            if name != "T0":
                with np.load(root / "T0.npz") as ref:
                    for k in ("initial_qpos", "target_world", "scoring_points", "scoring_goal",
                              "goal", "size", "rotation", "start", "yaw", "task"):
                        np.testing.assert_array_equal(data[k], ref[k])
        if not np.isfinite(d[valid]).all():
            raise RuntimeError("Nonfinite shadow")
        arm, wheel = describe(d[..., :12], valid), describe(d[..., 12:], valid)
        if (name == "T0" or "frozen" in name) and (arm["changed_frames"] or wheel["changed_frames"]):
            raise RuntimeError("Planner-off control mismatch")
        np.savez_compressed(root / (name+"-effect.npz"), diff=d, valid=valid)
        result.update(arm=arm, wheel=wheel, eval_s=tick()-t, elapsed_s=offset+tick()-start)
        summaries[name] = result
        write_json(root / "summary.json", summaries)
        print(name, result["all"], result["Air"], "arm", arm["changed_frames"],
              "wheel", wheel["changed_frames"], flush=True)

    if "T0" not in summaries:
        evaluate("T0", parent)
    for seed in SEEDS:
        first = None
        for mode in (MODES if seed == SEEDS[0] else MODES[::-1]):
            name = f"{seed}-{mode}"
            env, alg, cfg = build(N, seed, "C", True)
            stats = configure(alg, mode)
            actor = alg.get_policy()
            alg.train_mode()
            for k, v in actor.state_dict().items():
                torch.testing.assert_close(v, parent.state_dict()[k], rtol=0, atol=0)
            obs = env.get_observations()
            init = torch.cat((env.p.q, env.size, env.target_world.flatten(1),
                              obs["cloud"].flatten(1), env.score_world.flatten(1)), 1)
            if first is None:
                first = init.clone()
            torch.testing.assert_close(first, init, rtol=0, atol=0)
            if resume and (root / (name+".pt")).exists():
                records = (root / (name+".jsonl")).read_text().splitlines()
                if len(records) != UPDATES or json.loads(records[-1])["step"] != UPDATES:
                    raise ValueError("Incomplete training log")
                actor.load_state_dict(torch.load(root / (name+".pt"), map_location="cpu",
                                                 weights_only=True), strict=True)
                if changes(actor, initial) != json.loads((root / (name+"-changes.json")).read_text()):
                    raise RuntimeError("Mismatch in planner changes")
                if name not in summaries:
                    offset += json.loads(records[-1])["time_s"]
                    print("Restored", name, flush=True)
                    evaluate(name, actor)
                del alg, env, actor
                gc.collect()
                continue
            write_json(root / (name+"-config.json"), dict(ppo=cfg, planner=stats))
            print("Training", name, stats, flush=True)
            elapsed = 0.
            with (root / (name+".jsonl")).open("x", encoding="utf8") as log:
                for step in range(1, UPDATES+1):
                    row = update(env, alg)
                    elapsed += row["seconds"]
                    row.update(step=step, time_s=elapsed, planner=dict(stats))
                    print(json.dumps(row, allow_nan=False), file=log, flush=True)
                    if step == 1 or step % 12 == 0:
                        print(name, step, elapsed, stats, flush=True)
            diff = changes(actor, initial)
            if bool(sum(v["changed"] for v in diff.values())) != (mode != "frozen"):
                raise RuntimeError("No planner update or frozen drift")
            if stats["steps"] != UPDATES * cfg["algorithm"]["num_learning_epochs"] * cfg["algorithm"]["num_mini_batches"]:
                raise RuntimeError("Optimizer step count mismatch")
            write_json(root / (name+"-changes.json"), diff)
            save(root / (name+".pt"), actor.state_dict())
            evaluate(name, actor)
            del alg, env, actor
            gc.collect()
    print("Finished", tick()-start, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), "--resume" in sys.argv[2:])
