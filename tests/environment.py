"""在单卡验证子集 reset、目标点云接口和两个物理世界隔离。"""

import torch
from tacdex.cloud import surface, transform
from tacdex.env import BoxEnv


def verify():
    """比较质量与尺寸、一致的两厘米判据和外部目标切换。"""
    e = BoxEnv(4)
    p = e.p
    idx = e.ids[[1, 3]]
    untouched = e.ids[[0, 2]]
    snapshot = p.q[untouched].clone()
    target = e.target_world[untouched].clone()
    e.reset(idx)
    assert torch.equal(p.q[untouched], snapshot)
    assert torch.equal(e.target_world[untouched], target)
    assert torch.allclose(p.fields["geom_size"][:, p.geom], e.size / 2)
    assert torch.allclose(
        p.fields["body_mass"][:, p.box], e.size.prod(1) / (0.45 * 0.35 * 0.60)
    )
    obs1 = e.get_observations()
    obs2 = e.get_observations()
    assert torch.equal(obs1["cloud"][:, 1, :, :3], obs2["cloud"][:, 1, :, :3])
    assert not torch.equal(obs1["cloud"][:, 0, :, :3], obs2["cloud"][:, 0, :, :3])
    clouds = transform(
        surface(e.size[idx], generator=e.rng), p.pos[idx, p.box], p.rot[idx, p.box]
    )
    e.set_target(clouds, idx)
    raw, err = e._error(idx)
    assert raw.max().item() < 1e-5 and err.max().item() < 1e-3
    assert torch.equal(e.target_world[untouched], target)
    for _ in range(25):
        obs, reward, done, extra = e.step(torch.zeros_like(e.previous))
        assert torch.isfinite(reward).all()
    assert "episodes" in extra and extra["episodes"]["held"].all()
    print("通过随机尺寸、目标更新、世界隔离和连续 0.5 秒成功检查")


if __name__ == "__main__":
    verify()
