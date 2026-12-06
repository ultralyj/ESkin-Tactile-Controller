"""回归检查学习动作空间与真实夹持示教器的关节级兼容性。"""

import torch

from tacdex.cartesian import decode
from tacdex.env import BoxEnv
from tacdex.evaluate import fixed_cases
from tacdex.feedback import ObservedFeedback


def verify():
    """在靠近、夹持与搬运期间，用独立的关节映射核对任务空间标签。"""
    env = BoxEnv(24, auto_reset=False, geometry="cartesian")
    env.reset(env.ids, fixed_cases(env))

    def teacher():
        ctrl = ObservedFeedback(24, env.device, env.p.host, env.ready, env.p.limits)
        ctrl.law.raised_approach = True
        return ctrl

    reference, labels = teacher(), teacher()
    obs = env.get_observations()
    largest = 0.0
    with torch.inference_mode():
        for _ in range(env.max_episode_length):
            geom, a = reference.observe(obs["cloud"], obs["proprio"])
            _, state = labels.measure(obs["cloud"], obs["proprio"])
            plan = labels.law.command(*state, task_labels=True)
            b = decode(
                plan,
                obs["kinematics"],
                env.ready,
                env.p.limits[:, 1],
                env.p.limits[:, 0],
            )
            largest = max(largest, (a - b).abs().max().item())
            assert torch.isfinite(b).all() and largest < 0.002, largest
            assert "reference" not in obs and obs["context"].shape == (24, 34)
            obs, _, _, _ = env.step(a)
    print("最大归一化指令偏差", largest, "保持成功数", env.held.sum().item())


if __name__ == "__main__":
    verify()
