"""验证闭环参照只需要无序点云、关节角、底盘本体感知和静态模型。"""

import torch

from tacdex.env import BoxEnv
from tacdex.feedback import ObservedFeedback


def verify():
    env = BoxEnv(16, seed=42, auto_reset=False)

    def build():
        return ObservedFeedback(16, env.device, env.p.host, env.ready, env.p.limits)

    first, second = build(), build()
    rng = torch.Generator(device=env.device).manual_seed(42)
    obs = env.get_observations()
    for _ in range(40):
        p = obs["cloud"]
        order = torch.randperm(128, generator=rng, device=p.device)
        _, a = first.observe(p, obs["proprio"])
        _, b = second.observe(p[:, :, order], obs["proprio"])
        assert torch.isfinite(a).all() and a.abs().max() <= 1
        assert torch.allclose(a, b, atol=0.003)
        obs, _, _, _ = env.step(a)
    print("双臂和底盘指令通过独立点序回归")


if __name__ == "__main__":
    verify()
