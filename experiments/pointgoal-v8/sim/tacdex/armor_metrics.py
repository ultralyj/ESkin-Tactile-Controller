"""Shared CPU and Warp armor acceptance metrics."""

import numpy as np

GROUPS = (
    "left_forearm",
    "right_forearm",
    "left_upper",
    "right_upper",
    "torso_armor",
    "wrist_end",
    "bare_robot",
    "chassis",
    "ground",
)

_MOUNT_GROUPS = {
    "l_link4": 0,
    "r_link4": 1,
    "l_link2": 2,
    "r_link2": 3,
    "body_base_link": 4,
}
_SKIN_GEOMS = ("pad_", "board_", "cover_", "contact_")


def contact_links(model):
    """接触几何所属的机械连杆；壳体和每个独立触觉测点都固定在其安装连杆上。"""
    links = []
    for gid, body_id in enumerate(model.geom_bodyid):
        name = model.body(int(body_id)).name
        if (model.geom(gid).name or "").startswith(_SKIN_GEOMS):
            while name not in _MOUNT_GROUPS and body_id:
                body_id = model.body_parentid[body_id]
                name = model.body(int(body_id)).name
            if name not in _MOUNT_GROUPS:
                raise ValueError(f"Unknown mounting link for {model.geom(gid).name}")
        links.append(name)
    return links


def surface_groups(model):
    """按实体表面划分求解器接触。

    Args:
        model: 包含机器人和箱体的原生 MuJoCo 模型。

    Returns:
        按 geom ID 排列的整数数组 [ngeom]，分组名及顺序见 GROUPS。
    """
    groups = []
    for i, body in enumerate(contact_links(model)):
        geom = model.geom(i).name or ""
        group = 6
        if geom.startswith(_SKIN_GEOMS):
            group = _MOUNT_GROUPS[body]
        elif geom.startswith(("l_armor_forearm_", "r_armor_forearm_")):
            group = int(geom.startswith("r_"))
        elif geom.startswith(("l_armor_upper_", "r_armor_upper_")):
            group = 2 + int(geom.startswith("r_"))
        elif geom.startswith("armor_torso_"):
            group = 4
        elif body in (
            "l_link5",
            "l_link6",
            "r_link5",
            "r_link6",
            "l_camera_link",
            "r_camera_link",
        ):
            group = 5
        elif body == "base_link" or body.startswith("link_") and "wheel" in body:
            group = 7
        elif body == "world":
            group = 8
        groups.append(group)
    return np.asarray(groups, dtype=np.int32)


def summarize(load, area, airborne, clean_carry, weight):
    """从单回合轨迹计算悬空受力占比和严格盔甲搬运结果。

    Args:
        load: 每个 20 ms 周期各组的冲量 [T,9,2]，单位 N·s。末维依次是
            法向力的非负积分和施加于箱子的世界系竖直力积分，向上为正。
        area: 双侧臂甲实际承载的去重箱面格面积 [T]，单位 cm²。
        airborne: 箱底在世界系高于地面 5 cm 的控制步标记 [T]。
        clean_carry: 整回合无底盘事件，且在同一悬空段完成规定净位移和持稳。
        weight: 当前尺寸箱子的重力，单位 N。

    Returns:
        腕端事件、双侧臂甲支撑时间占比、盔甲法向及竖直贡献、面积和完成标记。
    """
    airborne = np.asarray(airborne, dtype=bool)
    normal, vertical = load[airborne].sum(0).T
    bilateral = (load[:, 0, 0] + load[:, 2, 0] > 2e-5) & (
        load[:, 1, 0] + load[:, 3, 0] > 2e-5
    )
    duty = float(bilateral[airborne].mean()) if airborne.any() else 0.0
    tip = bool((load[:, 5, 0] > 0).any())
    share = float(normal[:5].sum() / max(1e-12, normal[:8].sum()))
    support = float(vertical[:5].sum() / max(1e-12, airborne.sum() * 0.02 * weight))
    return dict(
        endpoint_loaded=tip,
        armor_bilateral_fraction=duty,
        armor_normal_share=share,
        armor_vertical_weight_fraction=support,
        armor_area_cm2=float(area[airborne].mean()) if airborne.any() else 0.0,
        armor_carry=bool(
            clean_carry and not tip and duty >= 0.9 and share >= 0.9 and support >= 0.8
        ),
    )
