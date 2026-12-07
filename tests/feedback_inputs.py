"""验证闭环参照只需要无序点云、关节角、底盘本体感知和静态模型。"""

import torch

from tacdex.cartesian import CartesianObservation
from tacdex.deployment import ARMOR_PLACEMENT_CALIBRATION
from tacdex.env import BoxEnv
from tacdex.feedback import ObservedFeedback
from tacdex.model import build_model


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


def verify_motion_damping():
    """位移差分只在连续末段启用，换目标时按实例清除差分。"""
    model, _ = build_model()
    feedback = CartesianObservation(
        2,
        "cpu",
        model,
        torch.zeros(12),
        torch.tensor(model.actuator_ctrlrange[2:], dtype=torch.float32),
    )
    grasp = ARMOR_PLACEMENT_CALIBRATION
    feedback.use_grasp_profile(grasp[:14])
    feedback.use_armor(grasp[14:])
    feedback.use_armor_motion_damping([0.10, 0.05, 0.5, 1.0, 0.2, 0.05])
    feedback.trim_fraction.fill_(1)
    carrying = torch.tensor([True, True])
    distance = torch.tensor([0.03, 0.06])
    for error in (0.02, 0.04):
        feedback.adjust = torch.ones((2, 23))
        feedback.armor_trim = torch.zeros((2, 31))
        feedback.armor_trim[:, 22:28] = error
        feedback._damp_armor_motion(carrying, distance)
    assert torch.allclose(feedback.armor_trim[:, 22], torch.full((2,), 0.065))
    assert torch.allclose(feedback.armor_trim[:, 25], torch.full((2,), 0.09))
    assert torch.allclose(feedback.adjust[:, 21], torch.tensor([0.8, 1.0]))
    feedback.new_target(torch.tensor([0]))
    feedback.armor_trim[:, 22:28] = 0.06
    feedback._damp_armor_motion(carrying, distance)
    assert torch.isclose(feedback.armor_trim[0, 25], torch.tensor(0.06))
    assert feedback.armor_trim[1, 25] > feedback.armor_trim[0, 25]
    print("点云末段阻尼的量纲、启用条件及逐实例换目标通过")


if __name__ == "__main__":
    verify_motion_damping()
    verify()
