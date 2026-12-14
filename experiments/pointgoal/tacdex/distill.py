"""从真实接触轨迹蒸馏任务空间学生，生成可由 PPO 续训的初始化。"""

import argparse
import copy
import json
from pathlib import Path

import torch
from rsl_rl.algorithms import PPO

from . import source_revision
from .cartesian import decode
from .env import BoxEnv
from .feedback import ObservedFeedback
from .policy import ppo_config


def learn(folder, rounds=4):
    """通过示教和学生混合执行采样，独立监督腕目标（m、rad）和底盘指令。

    Args:
        folder: 输出目录，保存最新一轮的学生初始化。
        rounds: 同一任务分布下的示教数据聚合轮数。
    """
    folder.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(42)
    n = 512
    env = BoxEnv(n, seed=42, auto_reset=False, geometry="cartesian")
    teacher = ObservedFeedback(n, env.device, env.p.host, env.ready, env.p.limits)
    teacher.law.raised_approach = True
    cfg = ppo_config(2048)
    for role in ("actor", "critic"):
        cfg[role].update(
            class_name="tacdex.cartesian:CartesianModel", hidden_dims=[128, 96]
        )
        cfg["obs_groups"][role] = ["context", "geometry", "proprio"]
    cfg["actor"]["planner_type"] = "factorized"
    cfg["actor"]["distribution_cfg"].update(init_std=0.008, std_range=[0.003, 0.025])
    cfg["algorithm"].update(learning_rate=0.00005, desired_kl=0.009, entropy_coef=0.001)
    opts = copy.deepcopy(cfg)
    opts["num_steps_per_env"] = 2
    alg = PPO.construct_algorithm(env.get_observations(), env, opts, env.device)
    actor = alg.get_policy()
    actor.planner.requires_grad_(True)
    optimizer = torch.optim.AdamW(
        actor.planner.parameters(), lr=0.0008, weight_decay=0.000001
    )
    config = {
        "env": env.cfg,
        "ppo": cfg,
        "seed": 42,
        "bootstrap": "cartesian_demonstrations",
        "git": source_revision(),
    }
    data, labels = [], []
    weight = env.ready.new_tensor([38] * 6 + [4] * 3 + [2, 2])
    for k in range(rounds):
        env.reset(env.ids)
        teacher.reset(env.ids)
        obs = env.get_observations()
        with torch.no_grad():
            for t in range(env.max_episode_length):
                _, measured = teacher.measure(obs["cloud"], obs["proprio"])
                plan = teacher.law.command(*measured, task_labels=True)
                if t % 3 == 0:
                    data.append(obs["context"].half())
                    labels.append(plan.half())
                if t % 20 == 0:
                    use_student = torch.rand(n, device=env.device) < min(0.92, k * 0.35)
                command = (
                    torch.where(
                        use_student[:, None], actor.planner(obs["context"]), plan
                    )
                    if k
                    else plan
                )
                a = decode(
                    command, obs["kinematics"], actor.home, actor.upper, actor.lower
                )
                obs, _, _, _ = env.step(a)
        x, y = torch.cat(data), torch.cat(labels)
        if len(x) > 600000:
            ids = torch.randperm(len(x), device=env.device)[:600000]
            x, y = x[ids], y[ids]
        data, labels = [x], [y]
        batches = 6500 if not k else 4200
        for it in range(batches):
            lr = (0.0008 if not k else 0.00035) * (
                0.10 + 0.90 * (1 - it / batches) ** 1.4
            )
            optimizer.param_groups[0]["lr"] = lr
            ids = torch.randint(len(x), (1024,), device=env.device)
            pred = actor.planner(x[ids].float())
            error = (pred - y[ids].float()) * weight
            loss = error.square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.planner.parameters(), 2.0)
            optimizer.step()
        print(
            json.dumps(
                {
                    "round": k + 1,
                    "samples": len(x),
                    "loss": loss.item(),
                    "held": env.held.float().mean().item(),
                    "errors": (error.detach() / weight).abs().mean(0).tolist(),
                }
            ),
            flush=True,
        )
        tmp = folder / "initial.tmp"
        torch.save(
            {
                "algorithm": alg.save(),
                "config": config,
                "iteration": 0,
                "demonstration_round": k + 1,
            },
            tmp,
        )
        tmp.replace(folder / "initial.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    learn(args.out)
