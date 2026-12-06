"""按接触对顺序、摩擦切向分量及实际机器人网格检验盔甲载荷统计。"""

import numpy as np
import warp as wp
from tacdex.armor import accumulate_loads, surface_groups, summarize
from tacdex.model import build_model


def main():
    """交换箱子在接触对内的位置，验证向上的摩擦力和相反的腕端压力。"""
    m, _ = build_model()
    groups = surface_groups(m)
    for name, expected in (
        ("l_link5", 5),
        ("r_link6", 5),
        ("base_link", 7),
        ("world", 8),
    ):
        ids = np.flatnonzero(m.geom_bodyid == m.body(name).id)
        assert len(ids) and (groups[ids] == expected).all()
    for j, prefix in enumerate(
        (
            "l_armor_forearm_",
            "r_armor_forearm_",
            "l_armor_upper_",
            "r_armor_upper_",
            "armor_torso_",
        )
    ):
        ids = [i for i in range(m.ngeom) if (m.geom(i).name or "").startswith(prefix)]
        assert ids and (groups[ids] == j).all()
    # 关节本身的碰撞几何须归到裸连杆，避免把整条 link4 都计作前臂甲。
    assert {0, 6} <= set(groups[m.geom_bodyid == m.body("l_link4").id])
    device = "cpu"

    def arr(data, dtype):
        return wp.array(np.asarray(data), dtype=dtype, device=device)

    pairs = [[0, 4], [4, 1], [2, 0], [2, 4], [3, 4]]
    frames = np.array([[[1, 0, 0], [0, 0, 1], [0, -1, 0]]] * len(pairs))
    frames[1] *= -1
    frames[1, 2] *= -1
    address = np.full((len(pairs), 6), -1, dtype=np.int32)
    address[0, :3] = [3, 5, 1]
    address[1, :3] = [2, 4, 0]
    address[2:4, 0] = 6
    force = [[0, 0, 7, 8, 3, 4, 0.0005]]
    loads = wp.zeros((1, 9, 2), dtype=float, device=device)
    wp.launch(
        accumulate_loads,
        len(pairs),
        inputs=[
            arr([5], int),
            arr(pairs, wp.vec2i),
            arr([0] * 5, int),
            arr(frames, wp.mat33),
            arr([3, 3, 1, 1, 3], int),
            arr(address, int),
            arr(force, float),
            arr([0, 1, 5, 7, 6], int),
            4,
            0.002,
            loads,
        ],
        device=device,
    )
    obs = loads.numpy()
    np.testing.assert_allclose(
        obs[0, :2], 0.002 * np.array([[8, 4], [7, 3]]), rtol=1e-6
    )
    assert not obs[0, 2:].any()
    trace = np.repeat(obs, 50, axis=0)
    passed = summarize(trace, np.ones(50), np.ones(50, bool), True, 0.7)
    assert passed["armor_carry"] and np.isclose(
        passed["armor_vertical_weight_fraction"], 1
    )
    trace[1, 5, 0] = 1e-6
    assert not summarize(trace, np.ones(50), np.ones(50, bool), True, 0.7)[
        "armor_carry"
    ]
    print("盔甲几何、双侧受力、箱体坐标符号、摩擦支撑及瞬时腕端接触均通过")


if __name__ == "__main__":
    main()
