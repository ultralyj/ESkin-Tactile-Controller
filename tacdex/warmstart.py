"""用单任务分布上的双臂示范预训练学生策略；验证和部署只用学生输出。"""

import argparse
import copy
from pathlib import Path
import json
import subprocess
import torch
from rsl_rl.algorithms import PPO

from .demonstrator import Expert
from .env import BoxEnv
from .policy import ppo_config


def learn(folder, n=512, rounds=6, memory=False):
    """从实际接触动力学轨迹拟合策略，并在学生访问的状态上追加示范。"""
    folder.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(42)
    env = BoxEnv(n, seed=42, auto_reset=False, geometry="memory" if memory else True)
    cfg = ppo_config(2048)
    for k in ("actor", "critic"):
        cfg[k].update(
            class_name="tacdex.policy:CarryModel", hidden_dims=[384, 256, 192]
        )
        cfg["obs_groups"][k] = ["geometry", "proprio"]
    cfg["actor"]["distribution_cfg"].update(init_std=0.035, std_range=[0.015, 0.12])
    cfg["algorithm"].update(learning_rate=0.00003, desired_kl=0.007)
    opts = copy.deepcopy(cfg)
    opts["num_steps_per_env"] = 2
    obs = env.get_observations()
    alg = PPO.construct_algorithm(obs, env, opts, env.device)
    actor = alg.get_policy()
    optimizer = torch.optim.AdamW(actor.parameters(), lr=0.0004, weight_decay=0.00001)
    config = dict(
        env=env.cfg,
        ppo=cfg,
        seed=42,
        bootstrap="demonstrations",
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    )
    xs = []
    ys = []
    for k in range(rounds):
        env.reset(env.ids)
        teacher = Expert(env)
        obs = env.get_observations()
        # 每个选择持续 12 个控制步，让学生实际访问偏离示范轨迹的状态。
        with torch.no_grad():
            for step in range(env.max_episode_length):
                data = actor.get_latent(obs)
                target = teacher.action()
                if step % 3 == 0:
                    xs.append(data.half())
                    ys.append(target.half())
                if step % 12 == 0:
                    student = torch.rand(n, device=env.device) < min(0.8, 0.20 * k)
                action = (
                    torch.where(student[:, None], actor.mean_action(data), target)
                    if k
                    else target
                )
                obs, _, _, _ = env.step(action)
        x = torch.cat(xs)
        y = torch.cat(ys)
        # 保留代表性片段，避免训练时间和设备内存随采集轮次无限增加。
        if len(x) > 500000:
            subset = torch.randperm(len(x), device=env.device)[:500000]
            xs = [x[subset]]
            ys = [y[subset]]
        for batch in range(4500 if k == 0 else 2500):
            idx = torch.randint(len(x), (768,), device=env.device)
            inputs = x[idx].float()
            # 遮挡最近动作，防止模型单纯复制上一拍而不响应物体几何。
            inputs[:, -14:] *= torch.rand(len(inputs), 1, device=env.device) > 0.5
            pred = actor.mean_action(inputs)
            err = (pred - y[idx].float()).square()
            loss = 8 * err[:, :12].mean() + err[:, 12:].mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 2.0)
            optimizer.step()
        print(
            json.dumps(
                dict(
                    round=k + 1,
                    samples=len(x),
                    loss=float(loss),
                    held=env.held.float().mean().item(),
                    height=env.max_height.mean().item(),
                )
            ),
            flush=True,
        )
        tmp = folder / "initial.tmp"
        torch.save(
            dict(
                algorithm=alg.save(),
                config=config,
                iteration=0,
                demonstration_round=k + 1,
            ),
            tmp,
        )
        tmp.replace(folder / "initial.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--memory", action="store_true")
    args = parser.parse_args()
    learn(args.out, memory=args.memory)
