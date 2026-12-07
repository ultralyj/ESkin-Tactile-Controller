"""从世界系点云独立运行策略，对照同一状态下训练环境中 actor 的输出。"""

import argparse
from pathlib import Path

import torch
from rsl_rl.utils import resolve_callable

from tacdex.deployment import load_policy
from tacdex.cloud import box_rotation
from tacdex.env import BoxEnv
from tacdex.inference import BoxController


def verify(checkpoint):
    """检查输入坐标、14 路输出、目标更新和状态重置。"""
    state = load_policy(checkpoint)
    cfg = state["config"]
    env = BoxEnv(
        16,
        seed=42,
        auto_reset=False,
        geometry=cfg["env"].get("geometry", False),
        grasp_profile=cfg["env"].get("grasp_profile"),
        armor_profile=cfg["env"].get("armor_profile"),
        armor_motion_damping=cfg["env"].get("armor_motion_damping"),
        primitives=cfg["env"].get("primitives", False),
        adaptive=cfg["env"].get("adaptive", False),
        recovery=cfg["env"].get("recovery", False),
    )
    controller = BoxController(checkpoint, 16, env.device)
    obs = env.get_observations()
    args = dict(cfg["ppo"]["actor"])
    kind = resolve_callable(args.pop("class_name"))
    reference = kind(obs, cfg["ppo"]["obs_groups"], "actor", 14, **args).to(env.device)
    reference.load_state_dict(state["algorithm"]["actor_state_dict"])
    reference.eval()
    with torch.inference_mode():
        for attempt in range(2):
            if attempt:
                env.reset(env.ids)
                controller.reset()
                env.set_target(env.target_world.clone())
                obs = env.get_observations()
            controller.set_target(env.target_world)
            steps = 600 if cfg["env"].get("grasp_profile") else 120
            for _ in range(steps):
                p = env.p
                yaw = torch.atan2(p.rot[:, p.base, 1, 0], p.rot[:, p.base, 0, 0])
                frame = box_rotation(yaw * 0, yaw * 0, yaw)
                xyz = p.pos[:, p.base]
                current = (
                    obs["cloud"][:, 0, :, :3] @ frame.transpose(1, 2) + xyz[:, None]
                )
                action = controller.act(current, xyz, yaw, obs["proprio"])
                a = reference(obs).clamp(-1, 1)
                assert (a - action).abs().max() < 0.004, (a - action).abs().max().item()
                joint, forward, turn = controller.physical_targets(action)
                assert (
                    joint.shape == (16, 12)
                    and forward.abs().max() <= 0.35
                    and turn.abs().max() <= 0.8
                )
                obs, _, _, _ = env.step(action)
    print("世界系点云控制接口、关节单位、重置与同状态策略动作通过")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    verify(parser.parse_args().checkpoint)
