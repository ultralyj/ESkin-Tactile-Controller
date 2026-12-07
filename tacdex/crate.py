"""刚体倒角周转箱的闭合网格与精确均质主惯量。"""

import numpy as np

CRATE_SIZE = (0.45, 0.35, 0.6)
BEVEL = 0.032


def hull():
    """生成沿竖直棱倒角的长方体凸网格。

    Returns:
        物体系顶点 [16, 3]（m）、三角索引 [28, 3] 和单位质量主惯量
        [3]（m²），轴顺序与物体系一致。
    """
    x, y, z = np.asarray(CRATE_SIZE) / 2
    c = BEVEL
    cross_section = np.array(
        [
            (x - c, y),
            (-x + c, y),
            (-x, y - c),
            (-x, -y + c),
            (-x + c, -y),
            (x - c, -y),
            (x, -y + c),
            (x, y - c),
        ]
    )
    nv = len(cross_section)
    vertices = np.concatenate(
        (
            np.column_stack((cross_section, np.full(nv, -z))),
            np.column_stack((cross_section, np.full(nv, z))),
        )
    )
    caps = [(0, i + 1, i) for i in range(1, nv - 1)]
    caps += [(nv, nv + i, nv + i + 1) for i in range(1, nv - 1)]
    sides = []
    for i in range(nv):
        j = (i + 1) % nv
        sides.extend([(i, j, nv + j), (i, nv + j, nv + i)])
    second = np.roll(cross_section, -1, axis=0)
    signed = cross_section[:, 0] * second[:, 1] - cross_section[:, 1] * second[:, 0]
    area = signed.sum() / 2
    var_xy = (
        (cross_section**2 + cross_section * second + second**2) * signed[:, None]
    ).sum(0) / (12 * area)
    variance = np.r_[var_xy, z * z / 3]
    return vertices, np.array(caps + sides), variance.sum() - variance
