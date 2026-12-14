"""PointGoal v3.0. P2 single GPU PPO with full ground-prefix accounting."""
import argparse
from contextlib import nullcontext
import gc
import json
from pathlib import Path
from unittest.mock import patch

import torch

from harbor.pointgoal.core import load, memory, read, save, sha, tick, write_json
from harbor.teacher22.edge_control import teacher, freeze, WEIGHTS
from harbor.teacher22.edge_ppo import Learner, Schedule, digest, log_prob
from .curriculum import PrefixSchedule, PrefixLibrary, StagedSchedule
from .panel import StageControl, PARENT, PANEL, run as evaluate

N, H, ROUNDS, SEED = 128, 24, 192, 326303
METRICS = ("open", "early", "loaded_air", "changed", "free_air", "prefix", "done", "hits",
           "drops_recorded", "fresh_frames", "pre_frames", "load_frames", "risk_frames")


def arms_for(stages):
    if "loaded" in stages:
        return "ABCD" if "pre" in stages else "ABD"
    return "GCDS" if "pre" in stages else ""


def fit_initial(root, env, control, policy):
    """Fit only a small residual head on 32 past training decisions."""
    from .bank import Bank, Snapshot
    data = load(root/"p1/states.pt")
    choices = read(root/"p1/paired.json")[:32]
    grid = read(root/"p1/spec.json")["grid"]
    assert all(r["stage"] == "pre" for r in choices)
    labels = [grid[min(r["repeat_wins"], key=lambda i:sum(v*v for v in grid[i]))]
              if r["repeat_wins"] else [0., 0.] for r in choices]
    with torch.no_grad():
        bank = Bank(env, control)
        snap = Snapshot({k:v[:32].to(env.device) for k,v in data.items()})
        before = bank.save(env.ids)
        obs = bank.restore(snap, env.ids, env.ids % 32)
        inputs = control.features(obs)[:32].clone()
        if not control.gate[:32].all():
            raise RuntimeError("Training window mismatch")
        bank.restore(before, env.ids)
        target = inputs.new_tensor(labels)
    opt = torch.optim.Adam(policy.mean.parameters(), lr=.001)
    losses = []
    for _ in range(128):
        loss = (policy(inputs).tanh()-target).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(loss.detach())
    summary = dict(samples=len(labels), updates=len(losses), labels=labels,
                   initial=float(losses[0]), final=float(losses[-1]))
    if not summary["final"] < summary["initial"]:
        raise RuntimeError("No improvement in supervised fit")
    write_json(root/"panel/S-fit.json", summary)
    save(root/"panel/S-fit.pt", dict(policy=policy.state_dict(), x=inputs, y=target))


def eligible(base, cand):
    before, after = set(base["clean"]), set(cand["clean"])
    checks = dict(net=len(after)-len(before), gained=sorted(after-before), lost=sorted(before-after),
                  hits_ok=cand["hit"] >= base["hit"],
                  events_ok=all(cand[k] <= base[k] for k in ("wrist", "chassis", "tipped")))
    checks["passed"] = checks["net"] >= 3 and checks["hits_ok"] and checks["events_ok"]
    return checks


class Session:
    def __init__(self, root, arm, stages, seed):
        self.arm, self.seed, self.stages = arm, seed, stages
        env, actor = teacher(N, seed, True)
        self.env = env
        freeze(actor, PARENT)
        self.anchor = digest(actor.state_dict().values())
        self.agent = Learner(env.device, seed)
        self.c = StageControl(env, actor, arm, self.agent.policy, stages)
        self.mixed = arm not in ("A", "G")
        self.restore = self.mixed and read(root/"p1/finished.json")["restore_ok"]
        if self.restore:
            self.s = StagedSchedule(env, seed, self.c, root/"library", stages)
        elif self.mixed:
            self.s = PrefixSchedule(env, seed, PrefixLibrary(root/"p1", env.device))
        else:
            self.s = Schedule(env, seed)
        self.obs = None
        self.initial = dict(actor=digest(self.agent.policy.state_dict().values()),
                            critic=digest(self.agent.value.state_dict().values()),
                            parent=self.anchor, seed=seed, first_bank=self.s.hashes["0"])
        if arm == "S":
            fit_initial(root, env, self.c, self.agent.policy)

    def context(self):
        if self.mixed and not self.restore:
            return patch("tacdex.env.sample_surface", self.s.sensor)
        return nullcontext()

    @torch.no_grad()
    def collect(self):
        storage, stats = [], []
        env, c, s, agent = self.env, self.c, self.s, self.agent
        if self.obs is None:
            self.obs = env.get_observations()
            if self.restore:
                s.install()
        for _ in range(H):
            x = c.features(self.obs)
            if self.mixed:
                prefix = env.episode_length_buf < s.start
                c.gate = c.gate & ~prefix[:, None]
                x[:, 105:107] = torch.where(c.gate, c.state, 0.)
                group = s.group.clone()
            else:
                group = torch.zeros_like(env.ids)
                prefix = group.bool()
            opened = c.gate[:, 0].clone()
            early = opened & ~c.loaded[:, 0]
            air = opened & c.loaded[:, 0] & (s.task == 1)
            mean = agent.policy(x)
            raw = mean + agent.policy.log_std.exp() * s.sample()
            lp = log_prob(raw, mean, agent.policy.log_std)
            action = c.act(self.obs, raw)
            val = agent.critic(x)
            self.obs, reward, done, extra = env.step(action)
            m = extra["metrics"]
            error, changed = c.after(m["applied_action"], done)
            valid = ((env.p.history_t == 0) & torch.isfinite(x).all(1)
                     & torch.isfinite(env.p.q).all(1) & torch.isfinite(reward)
                     & torch.isfinite(action).all(1) & (error <= 1e-6))
            changed = changed > 1e-6
            stats.append(torch.stack([opened.sum(), early.sum(), air.sum(), changed.sum(),
                         (air & changed & ~c.saturated).sum(), prefix.sum(), done.sum(),
                         m["success"].sum(), (m["dropped"] & done).sum(),
                         *[(group == i).sum() for i in range(4)],
                         (~valid).sum(), error.max(), reward.sum()]))
            storage.append((x, raw, lp, opened, val, reward, done))
            if self.restore:
                s.install()
        stats = torch.stack(stats)
        peak = stats[:, -2].max().item()
        sums = stats.sum(0).tolist()
        if sums[-3] or not peak <= 1e-6:
            raise RuntimeError(f"Bad motion guard or non-finite transition {sums}")
        metrics = dict(zip(METRICS, map(int, sums[:-3]), strict=True))
        metrics.update(guard=peak, mean_reward=sums[-1]/(N*H))
        batch = tuple(torch.stack(col) for col in zip(*storage))
        return batch, agent.critic(c.features(self.obs)), metrics

    def train(self, root, started, rounds):
        arm, agent, s = self.arm, self.agent, self.s
        totals = dict.fromkeys(METRICS, 0)
        dest = root/"panel"
        write_json(dest/f"{arm}-initial.json", self.initial)
        with self.context(), (dest/f"{arm}.jsonl").open("x", encoding="utf8") as f:
            for step in range(1, rounds+1):
                if tick()-started > 1540:
                    raise TimeoutError(f"Training time cap for {arm}")
                batch, bootstrap, metrics = self.collect()
                opt = agent.update(batch, bootstrap)
                for key in METRICS:
                    totals[key] += metrics[key]
                row = dict(step=step, time_s=tick()-started, **metrics, **opt, **memory())
                print(json.dumps(row, allow_nan=False), file=f, flush=True)
                if step % 12 == 0 or step == rounds:
                    print(arm, step, totals, opt["actor_steps"], round(row["time_s"], 1), flush=True)
                if step % 48 == 0 or step == rounds:
                    if digest(self.c.actor.state_dict().values()) != self.anchor:
                        raise RuntimeError("F teacher changed")
                    if not all(torch.isfinite(p).all() for module in (agent.policy, agent.value)
                               for p in module.parameters()):
                        raise RuntimeError("Non-finite parameters")
                    ck = dict(version="3.0.0", arm=arm, stages=self.stages, seed=self.seed,
                              parent=PARENT, parent_sha=WEIGHTS[str(PARENT)], step=step,
                              totals=totals, initial=self.initial, resume_world=False,
                              scene_hashes=s.hashes, **agent.state())
                    save(dest/f"{arm}{step}.pt", ck)
        if self.mixed:
            history = torch.cat(s.history).cpu()
            save(dest/f"{arm}-starts.pt", history)
            print("mix", torch.bincount(history[:, 2]).tolist(), flush=True)
        if totals["fresh_frames"] + sum(totals[k] for k in
                ("pre_frames", "load_frames", "risk_frames")) != rounds*N*H:
            raise RuntimeError("Incomplete rollout accounting")
        if rounds == ROUNDS and (not agent.actor_steps or not totals["changed"]):
            raise RuntimeError("Policy did not exercise control")
        return dict(arm=arm, totals=totals, steps=N*H*rounds, actor_steps=agent.actor_steps,
                    critic_steps=agent.value_steps, train_including_init_s=tick()-started,
                    rounds=rounds, seed=self.seed)


def run(root, arms=None):
    p1 = read(root/"p1/finished.json")
    assert p1["status"] == "complete"
    stages = [name for name, r in p1["phases"].items() if r["passed"]]
    permitted = arms_for(stages)
    arms = arms or permitted
    if not arms or not set(arms).issubset(set(permitted)):
        raise ValueError("No eligible stage or invalid arms")
    panel = root/"panel"
    base = read(panel/"F-audit.json")
    repeat = read(panel/"Frepeat-audit.json")
    assert base["seed"] == repeat["seed"] == PANEL
    manifest = dict(version="3.0.0", n=N, horizon=H, rounds=ROUNDS, seed=SEED,
                    arms=permitted, parent=PARENT, stages=stages, dev=PANEL,
                    p1_sha=sha(root/"p1/finished.json"),
                    sampling="bank" if p1["restore_ok"] else "ground_prefix",
                    device=torch.cuda.get_device_name())
    plan = root/"p2-spec.json"
    if plan.exists():
        assert read(plan) == manifest
    else:
        write_json(plan, manifest)
    for arm in arms:
        if (panel/f"{arm}.jsonl").exists():
            raise FileExistsError(arm)
        started = tick()
        session = Session(root, arm, stages, SEED)
        result = session.train(root, started, ROUNDS)
        del session
        gc.collect()
        torch.cuda.empty_cache()
        tag = f"{arm}{ROUNDS}"
        write_json(panel/f"{arm}-train.json", result)
        evaluate(panel, [tag])
        score = read(panel/f"{tag}-audit.json")
        result.update(seconds=tick()-started, score=score, decision=eligible(base, score),
                      vs_repeat=eligible(repeat, score))
        write_json(panel/f"{arm}-result.json", result)
        print("decision", result, flush=True)
        if result["seconds"] >= 1800:
            raise TimeoutError(arm)
        gc.collect()
        torch.cuda.empty_cache()
    if all((panel/f"{arm}-result.json").exists() for arm in permitted):
        outcomes = [read(panel/f"{arm}-result.json") for arm in permitted]
        assert all(read(panel/f"{arm}-initial.json") == read(panel/f"{permitted[0]}-initial.json")
                   for arm in permitted)
        winners = [r["arm"] for r in outcomes if r["decision"]["passed"]]
        write_json(root/"p2-finished.json", dict(outcomes=outcomes, eligible=winners,
                   next_stage="P3" if winners else "stop"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--arms")
    args = parser.parse_args()
    run(args.root, args.arms)
