"""PointGoal v2.2.5 serial, gated local PPO. One process retains live worlds."""
import gc
import json
from pathlib import Path
import shutil
import sys

import torch
import warp as wp

from harbor.pointgoal.core import memory, read, save, sha, tick, write_json
from . import edge_eval, edge_metrics
from .edge_control import Control, WEIGHTS, freeze, teacher
from .edge_ppo import Learner, Schedule, digest, log_prob

N, HORIZON = 64, 24
ORDER = ("303-R", "303-E", "404-E", "404-R")


class Trial:
    def __init__(self, root, name, smoke=False):
        self.root, self.name = root, name
        parent, mode = name.split("-")
        self.seed = 225000 + int(parent)
        self.tag = ("smoke-" if smoke else "") + name
        env, actor = teacher(N, self.seed, True)
        freeze(actor, parent)
        self.frozen = digest(actor.state_dict().values())
        self.schedule = Schedule(env, self.seed)
        self.learner = Learner(env.device, self.seed)
        self.c = Control(env, actor, mode, self.learner.policy)
        self.obs = env.get_observations()
        self.episodes = set()
        self.index = self.air_steps = self.free = self.opened = 0
        self.elapsed = self.max_grad = self.max_leak = 0.
        self.log = root / (self.tag+".jsonl")
        if self.log.exists():
            raise FileExistsError(self.log)
        self.initial = dict(seed=self.seed, parent=WEIGHTS[parent],
            policy=digest(self.learner.policy.state_dict().values()),
            critic=digest(self.learner.value.state_dict().values()),
            scene=digest([env.p.q, env.size, env.target_world, env.score_world,
                          self.obs["cloud"], self.schedule.noise]),
            counts=torch.bincount(self.schedule.task, minlength=3).tolist())
        write_json(root / (self.tag+"-start.json"), self.initial)
        other = root / (self.tag[:-1] + ("E" if mode == "R" else "R") + "-start.json")
        if other.exists() and read(other) != self.initial:
            raise ValueError("Unpaired initialization")

    @torch.no_grad()
    def collect(self):
        c, agent, sched = self.c, self.learner, self.schedule
        env = c.env
        storage, stats, episodes = [], [], []
        for _ in range(HORIZON):
            x = c.features(self.obs)
            opened = c.gate[:, 0]
            air = opened & (sched.task == 1)
            valid_air = air & (c.edge[:, 4:6] > 0).all(1)
            episodes.append(torch.where(air, sched.episode*N + env.ids, -1))
            mean = agent.policy(x)
            raw = mean + agent.policy.log_std.exp() * sched.sample()
            lp = log_prob(raw, mean, agent.policy.log_std)
            action = c.act(self.obs, raw)
            value = agent.critic(x)
            self.obs, reward, done, extra = env.step(action)
            m = extra["metrics"]
            error, changed = c.after(m["applied_action"], done)
            if self.index == 0 and not storage and not torch.equal(mean, torch.zeros_like(mean)):
                raise RuntimeError("Nonzero initial correction")
            good = (changed > 1e-6) & ~c.saturated
            bad = (env.p.history_t.bool() | ~torch.isfinite(env.p.q).all(1)
                   | ~torch.isfinite(c.edge).all(1) | ~torch.isfinite(action).all(1))
            stats.append(torch.stack((air.sum(), (air & good).sum(), opened.sum(),
                (opened & good).sum(), (changed > 1e-6).sum(), error.amax(), bad.sum(),
                done.sum(), reward.sum(), (air & c.saturated).sum(),
                valid_air.sum())))
            storage.append((x, raw, lp, opened, value, reward, done))
        self.episodes.update(torch.stack(episodes).unique().tolist())
        self.episodes.discard(-1)
        totals = torch.stack(stats)
        peak = float(totals[:, 5].amax())
        sums = totals.sum(0).tolist()
        if not peak <= 1e-6 or sums[6]:
            raise RuntimeError(f"Invalid training transition {peak} {sums}")
        self.air_steps += int(sums[0])
        self.free += int(sums[1])
        self.opened += int(sums[2])
        self.max_leak = max(self.max_leak, peak)
        metrics = dict(air=int(sums[0]), unsaturated_air=int(sums[1]), open=int(sums[2]),
                       unsaturated=int(sums[3]), changed=int(sums[4]), max_error=peak,
                       episodes=int(sums[7]), reward=sums[8]/(N*HORIZON), saturated_air=int(sums[9]),
                       valid_air=int(sums[10]))
        batch = tuple(torch.stack(col) for col in zip(*storage))
        return batch, agent.critic(c.features(self.obs)), metrics

    def screen(self):
        fraction = self.free / max(self.air_steps, 1)
        passed = (len(self.episodes) >= 8 and self.air_steps >= 1000
                  and fraction >= .1 and self.max_grad > 0 and self.max_leak <= 1e-6)
        return dict(rounds=self.index, env_steps=self.index*N*HORIZON, air_episodes=len(self.episodes),
                    air_steps=self.air_steps, opened=self.opened, unsaturated_air=self.free,
                    fraction=fraction, grad=self.max_grad, leak=self.max_leak, passed=passed,
                    actor_steps=self.learner.actor_steps, critic_steps=self.learner.value_steps,
                    skipped=self.index*9-self.learner.actor_steps, seconds=self.elapsed,
                    steps_s=self.index*N*HORIZON/self.elapsed, supported_s=self.opened/self.elapsed)

    def advance(self, end, smoke=False):
        env = self.c.env
        torch.cuda.synchronize()
        torch.cuda.set_stream(env.p.torch_stream)
        wp.set_stream(env.p.wp_stream)
        print("training", self.tag, self.index, end, self.initial["counts"], memory(), flush=True)
        with self.log.open("a", encoding="utf8") as log:
            while self.index < end:
                start = tick()
                batch, bootstrap, metrics = self.collect()
                stats = self.learner.update(batch, bootstrap)
                self.max_grad = max(self.max_grad, stats["grad"])
                self.index += 1
                self.elapsed += tick()-start
                row = dict(step=self.index, time_s=self.elapsed, **metrics, **stats, **memory())
                print(json.dumps(row, allow_nan=False), file=log, flush=True)
                if self.index % 6 == 0 or self.index == end:
                    print(self.tag, self.index, self.screen(), flush=True)
                if self.index % 12 == 0 and not smoke:
                    self.checkpoint()
        if not all(torch.isfinite(p).all() for model in (self.learner.policy, self.learner.value)
                   for p in model.parameters()):
            raise RuntimeError("Non-finite PPO weights")
        if digest(self.c.actor.state_dict().values()) != self.frozen:
            raise RuntimeError("Teacher parameters changed")
        report = self.screen()
        write_json(self.root / f"{self.tag}{end}-screen.json", report)
        return report

    def checkpoint(self):
        tag = self.name + str(self.index)
        sched = self.schedule
        ck = dict(version="2.2.5", tag=tag, seed=self.seed, step=self.index, **self.learner.state(),
                  scene_hashes=sched.hashes, episode=sched.episode, age=self.c.env.episode_length_buf,
                  scene_rng=self.c.env.rng.get_state(), cpu_rng=torch.get_rng_state(),
                  gpu_rng=torch.cuda.get_rng_state(), stats=self.screen(), initial=self.initial,
                  resume_world=False)
        save(self.root / (tag+".pt"), ck)


def archive(root):
    src = Path(__file__).resolve().parent
    base = src.parents[1]
    files = [*src.glob("*.py"), src/"PLAN_v2.2.5.md", *base.glob("tacdex/*.py"),
             *base.glob("harbor/pointgoal/*.py"), *base.glob("harbor/phase1/*.py")]
    hashes = {}
    for path in files:
        name = path.relative_to(base)
        to = root / "source" / name
        to.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, to)
        hashes[str(name)] = sha(path)
    spec = dict(version="2.2.5", device=torch.cuda.get_device_name(), weights=WEIGHTS,
                n=N, horizon=HORIZON, order=ORDER, seeds=[225303, 225404], dev=221217,
                test=225051, tasks=[.15, .70, .15], stages=[48, 96, 192], sources=hashes,
                widths=[64,64], lr=.00005, gamma=.995, lam=.97, initial_std=.15,
                clip=.2, entropy=.001, epochs=3, batches=3, limits=[.01, .05], rate=[.001, .004])
    write_json(root / "spec.json", spec)


def paired(trials, parent):
    a, b = (trials[f"{parent}-{mode}"].schedule.hashes for mode in "RE")
    if any(a[k] != b[k] for k in a.keys() & b.keys()):
        raise ValueError("Scene/noise bank mismatch")


def train(root):
    if (root / "spec.json").exists():
        raise FileExistsError("Use a fresh trial, no partial physics restart")
    for parent in ("303", "404"):
        for label in ("F", "repeat"):
            if read(root/f"{parent}-{label}-audit.json")["edge_coverage"] < .8:
                raise ValueError("Poor contact coverage")
    if not edge_metrics.main(root)["coverage_ok"]:
        raise ValueError("Baseline replay audit failed")
    archive(root)
    for name in ORDER[:2]:
        trial = Trial(root, name, True)
        trial.advance(2, smoke=True)
        del trial
        gc.collect()
    trials = {}
    for name in ORDER:
        trials[name] = Trial(root, name)
        trials[name].advance(48)
        if name in ("303-E", "404-R"):
            parent = name[:3]
            paired(trials, parent)
            passed = all(trials[f"{parent}-{m}"].screen()["passed"] for m in "RE")
            if not passed:
                edge_eval.run(root, [key+"48" for key in trials])
                edge_metrics.main(root)
                return dict(action="stop", reason="sample_screen", parent=parent)
    edge_eval.run(root, [name+"48" for name in ORDER])
    first = edge_metrics.main(root)["runs"]
    # Flag collapse across both independent parent policies, not isolated losses.
    for mode in "RE":
        rows = [first[f"{s}-{mode}48"] for s in (303, 404)]
        if all(r["Air"]["grasp"] == 0 or r["all"]["hit"] == 0 for r in rows):
            return dict(action="stop", reason="collapse_at_48", mode=mode)
    gc.collect()
    for level in (96, 192):
        for trial in trials.values():
            trial.advance(level)
        for parent in ("303", "404"):
            paired(trials, parent)
        edge_eval.run(root, [name+str(level) for name in ORDER])
        decision = edge_metrics.main(root)["decision"]
        print("decision", decision, flush=True)
        if decision["action"] == "test":
            trials.clear()
            del trial
            gc.collect()
            torch.cuda.empty_cache()
            selected = decision["selected"]
            dest = root/"test"
            dest.mkdir()
            write_json(dest/"selection.json", dict(decision=decision, spec=sha(root/"spec.json"),
                hashes={k:sha(root/(k+selected[1:]+".pt")) for k in ORDER}))
            edge_eval.run(dest, ["303-F", "404-F"] + [k+selected[1:] for k in ORDER], test=True)
            edge_metrics.main(dest)
            return decision
        if decision["action"] == "stop":
            return decision
        if decision["action"] != "extend":
            raise RuntimeError(decision)
    raise RuntimeError("Missing stop decision")


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    decision = train(folder)
    print("finished", decision, flush=True)
    write_json(folder/"finished.json", decision)
