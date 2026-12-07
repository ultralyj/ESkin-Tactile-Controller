"""执行完整 GPU rollout 和 PPO 更新，保存可恢复检查点与 W&B 数据。"""

import argparse
import copy
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
import wandb
from rsl_rl.algorithms import PPO

from . import source_revision
from .env import BoxEnv
from .deployment import ARMOR_TRAIN_POSE, ARMOR_ALIGNMENT, CARRY_PROFILE, load_policy
from .policy import ppo_config
from .schedule import KEEP, SAVE_EVERY, VIDEO_EVERY, checkpoint_step, record_step


def tracking(path, config):
    """用当前账号记录 tacdex 项目；无登录状态时写入可同步的离线运行。"""
    mode = os.environ.get("WANDB_MODE")
    if not mode:
        try:
            key = wandb.api.api_key
        except Exception:
            key = None
        mode = "online" if key else "offline"
    options = dict(
        project="tacdex", name=path.name, dir=str(path.resolve()), config=config
    )
    try:
        return wandb.init(
            **options, mode=mode, settings=wandb.Settings(init_timeout=25)
        )
    except wandb.Error:
        if mode != "online":
            raise
        return wandb.init(**options, mode="offline")


def run(
    n,
    updates,
    path,
    resume=None,
    feedback=False,
    anchor=False,
    alignment_reward=False,
    grasp_reward=False,
    grasp_profile=None,
    armor_profile=None,
    multi_object=False,
    adaptive=False,
    task_residual=False,
    com_shift=None,
    transport_domain=False,
    ground_friction=None,
):
    """使用固定种子 42 启动或续训，在每次更新后落盘指标。"""
    if n < 1 or updates < 1:
        raise ValueError("并行环境数和新增 PPO 更新数都必须大于零")
    path.mkdir(parents=True, exist_ok=True)
    if (path / "metrics.jsonl").exists() and not resume:
        raise FileExistsError(f"输出目录已包含实验，请指定新的目录或 --resume: {path}")
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("highest")
    state = load_policy(resume) if resume else None
    use_geometry = state["config"]["env"].get("geometry", False) if state else False
    if feedback:
        use_geometry = "feedback"
    alignment_reward = alignment_reward or bool(
        state and state["config"]["env"].get("alignment_reward")
    )
    grasp_reward = grasp_reward or bool(
        state and state["config"]["env"].get("grasp_reward")
    )
    if grasp_profile is None and state:
        grasp_profile = state["config"]["env"].get("grasp_profile")
    if grasp_reward and use_geometry == "cartesian" and grasp_profile is None:
        grasp_profile = list(CARRY_PROFILE)
    if grasp_profile is not None and use_geometry != "cartesian":
        raise ValueError("大面积抓取参数需要双腕任务空间策略")
    if armor_profile is None and state:
        armor_profile = state["config"]["env"].get("armor_profile")
    if armor_profile is not None:
        if use_geometry != "cartesian" or grasp_profile is None:
            raise ValueError("前臂甲模式需要带夹持几何参数的笛卡尔检查点")
        grasp_reward = True
    from .mixed import MixedEnv

    multi_object = multi_object or bool(
        state and state["config"]["env"].get("kind") == "mixed"
    )
    adaptive = adaptive or bool(state and state["config"]["env"].get("adaptive"))
    previous_task_residual = bool(
        state and state["config"]["ppo"]["actor"].get("task_residual")
    )
    task_residual = task_residual or previous_task_residual
    if task_residual and armor_profile is None:
        raise ValueError("任务空间残差需要存有盔甲参数的策略")
    if com_shift is None:
        com_shift = state["config"]["env"].get("com_shift", 0.0) if state else 0.0
    transport_domain = transport_domain or bool(
        state and state["config"]["env"].get("transport_domain")
    )
    if transport_domain and armor_profile is None:
        raise ValueError("输运奖励需要存有盔甲参数的策略")
    if ground_friction is None and state:
        ground_friction = state["config"]["env"].get("ground_friction")
    armor_motion_damping = (
        state["config"]["env"].get("armor_motion_damping") if state else None
    )
    env = (MixedEnv if multi_object else BoxEnv)(
        n,
        seed,
        geometry=use_geometry,
        alignment_reward=alignment_reward or grasp_reward,
        grasp_reward=grasp_reward,
        grasp_profile=grasp_profile,
        armor_profile=armor_profile,
        adaptive=adaptive,
        carry_reward=task_residual or transport_domain,
        transport_domain=transport_domain,
        com_shift=com_shift,
        ground_friction=ground_friction,
        armor_motion_damping=armor_motion_damping,
    )
    env.terminate_on_success = False
    env.cfg["terminate_on_success"] = False
    cfg = (
        copy.deepcopy(state["config"]["ppo"])
        if state and use_geometry
        else ppo_config(n)
    )
    if feedback and state is None:
        for role in ("actor", "critic"):
            cfg[role].update(class_name="tacdex.policy:FeedbackModel")
            cfg["obs_groups"][role] = ["geometry", "proprio", "reference"]
        cfg["actor"]["distribution_cfg"].update(init_std=0.018, std_range=[0.008, 0.05])
        cfg["algorithm"].update(learning_rate=0.00007, desired_kl=0.012)
    if anchor:
        if not state or state["config"]["env"].get("geometry") != "memory":
            raise ValueError("需要带夹持记忆的示教初始化")
        cfg["actor"]["class_name"] = "tacdex.policy:AnchoredCarryModel"
        cfg["actor"]["distribution_cfg"].update(init_std=0.028, std_range=[0.012, 0.09])
        cfg["algorithm"].update(learning_rate=0.0001, desired_kl=0.013)
    if task_residual:
        cfg["actor"]["task_residual"] = True
    cfg["algorithm"]["num_mini_batches"] = max(1, n * cfg["num_steps_per_env"] // 512)
    commit = source_revision()
    config = dict(
        num_envs=n,
        seed=seed,
        env=env.cfg,
        ppo=cfg,
        git=commit,
        gpu=torch.cuda.get_device_name(),
        control_hz=50,
        checkpoint_interval=SAVE_EVERY,
        checkpoints_kept=KEEP,
        video_interval=VIDEO_EVERY,
    )
    obs = env.get_observations()
    alg = PPO.construct_algorithm(obs, env, copy.deepcopy(cfg), env.device)
    first = 0
    if resume:
        if anchor:
            weights = state["algorithm"]["actor_state_dict"]
            alg.get_policy().base_mlp.load_state_dict(
                {k[4:]: v for k, v in weights.items() if k.startswith("mlp.")}
            )
        else:
            alg.load(
                state["algorithm"],
                load_cfg=None
                if task_residual == previous_task_residual
                else dict(actor=True, critic=True, optimizer=False, iteration=False),
                strict=True,
            )
            if task_residual and not previous_task_residual:
                # 新输出与旧关节残差的意义不同，从零修正继承原抱持先验。
                from torch import nn

                head = next(
                    m
                    for m in reversed(list(alg.get_policy().mlp.modules()))
                    if isinstance(m, nn.Linear)
                )
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)

        first = state["iteration"]
        history = path / "metrics.jsonl"
        if history.exists():
            with history.open() as stream:
                last_line = next(
                    (line for line in reversed(stream.readlines()) if line.strip()), ""
                )
            if last_line and json.loads(last_line)["iteration"] > first:
                raise ValueError(
                    "该目录已有更晚更新。请指定新的 --out，以保留已有训练历史。"
                )
    (path / "config.json").write_text(json.dumps(config, indent=2))
    log = tracking(path, config)
    if log.url:
        (path / "wandb-url.txt").write_text(log.url)
    alg.train_mode()
    duration = []
    last = first
    try:
        for it in range(first + 1, first + updates + 1):
            torch.cuda.synchronize()
            start = time.perf_counter()
            sample, episodes = {}, {}
            with torch.inference_mode():
                for _ in range(cfg["num_steps_per_env"]):
                    action = alg.act(obs)
                    obs, reward, done, extra = env.step(action)
                    alg.process_env_step(obs, reward, done, extra)
                    for key, t in {**extra["metrics"], "reward": reward}.items():
                        sample.setdefault(key, []).append(t.mean())
                    for key, t in extra.get("episodes", {}).items():
                        episodes.setdefault(key, []).append(t)
                alg.compute_returns(obs)
            torch.cuda.synchronize()
            mid = time.perf_counter()
            losses = alg.update()
            torch.cuda.synchronize()
            end = time.perf_counter()
            if any(
                e.p.history_t.any() or not torch.isfinite(e.p.q).all()
                for e in getattr(env, "shards", [env])
            ):
                raise RuntimeError("物理状态非有限或约束缓冲区溢出")
            metrics = {k: torch.stack(v).mean().item() for k, v in sample.items()}
            metrics.update(
                {
                    f"episode/{k}": torch.cat(v).float().mean().item()
                    for k, v in episodes.items()
                }
            )
            metrics.update({f"ppo/{k}": float(v) for k, v in losses.items()})
            total, free = torch.cuda.mem_get_info()[1], torch.cuda.mem_get_info()[0]
            metrics.update(
                iteration=it,
                env_steps=it * n * cfg["num_steps_per_env"],
                steps_per_s=n * cfg["num_steps_per_env"] / (end - start),
                rollout_s=mid - start,
                update_s=end - mid,
                gpu_used_gib=(total - free) / 2**30,
                torch_peak_gib=torch.cuda.max_memory_allocated() / 2**30,
            )
            if not all(math.isfinite(v) for v in metrics.values()):
                raise RuntimeError(f"训练产生非有限指标: {metrics}")
            with (path / "metrics.jsonl").open("a") as stream:
                print(json.dumps(metrics), file=stream)
            upload = dict(metrics)
            if it % SAVE_EVERY == 0:
                saved = checkpoint_step(
                    path / "checkpoints",
                    it,
                    dict(algorithm=alg.save(), iteration=it, config=config),
                    log.dir,
                )
                slot = (it // SAVE_EVERY - 1) % KEEP + 1
                log.save(
                    str(Path(log.dir) / "checkpoints" / f"slot_{slot}.pt"),
                    base_path=log.dir,
                    policy="now",
                )
                upload["latest_checkpoint"] = str(saved)
            if it % VIDEO_EVERY == 0:
                movie = record_step(
                    path / "videos",
                    it,
                    alg.get_policy(),
                    cfg,
                    env.geometry,
                    grasp_profile,
                    armor_profile,
                    multi_object,
                    adaptive,
                    armor_motion_damping,
                )
                upload["policy_video"] = wandb.Video(str(movie), format="mp4")
            log.log(upload, step=it)
            print(json.dumps(metrics), flush=True)
            duration.append(end - start)
            last = it
        # 丢弃首个更新的优化器预热时间，两档使用相同计时边界。
        elapsed = duration[1:] or duration
        summary = dict(
            num_envs=n,
            updates=updates,
            iteration=last,
            steps_per_s=n * cfg["num_steps_per_env"] * len(elapsed) / sum(elapsed),
            overflow=False,
        )
        (path / "result.json").write_text(json.dumps(summary, indent=2))
        log.summary.update(summary)
    finally:
        log.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--envs", type=int, required=True)
    parser.add_argument("--updates", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--feedback", action="store_true")
    parser.add_argument("--anchor", action="store_true")
    parser.add_argument("--alignment-reward", action="store_true")
    parser.add_argument("--grasp-reward", action="store_true")
    parser.add_argument("--grasp-profile", type=float, nargs="+")
    armor = parser.add_mutually_exclusive_group()
    armor.add_argument("--armor-profile", type=float, nargs="+")
    armor.add_argument(
        "--armor-carry",
        dest="armor_profile",
        action="store_const",
        const=list(ARMOR_TRAIN_POSE + ARMOR_ALIGNMENT),
        help="用前臂甲抱持、腕端避让与末段点云对齐续训",
    )
    parser.add_argument("--multi-object", action="store_true")
    parser.add_argument("--adaptive", action="store_true")
    parser.add_argument(
        "--task-residual",
        action="store_true",
        help="由 PPO 学习甲片位置、压紧量和转角残差",
    )
    parser.add_argument("--com-shift", type=float, help="随机质心偏移的各轴最大比例")
    parser.add_argument(
        "--transport-domain",
        action="store_true",
        help="固定使用箱子和圆桶的承载、倾斜目标及输运奖励",
    )
    parser.add_argument(
        "--ground-friction", type=float, nargs=2, metavar=("MIN", "MAX")
    )
    args = parser.parse_args()
    run(
        args.envs,
        args.updates,
        args.out,
        args.resume,
        args.feedback,
        args.anchor,
        args.alignment_reward,
        args.grasp_reward,
        args.grasp_profile,
        args.armor_profile,
        args.multi_object,
        args.adaptive,
        args.task_residual,
        args.com_shift,
        args.transport_domain,
        args.ground_friction,
    )
