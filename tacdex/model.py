"""构建 RML63 地面抱箱场景及其执行器配置。"""

from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .crate import CRATE_SIZE, hull

ASSETS = Path(__file__).resolve().parents[1] / "assets"
ARMS = [f"{side}_joint{i}" for side in ("l", "r") for i in range(1, 7)]
NOMINAL = np.array([0.45, 0.35, 0.60])
DIMENSIONS = {
    "box": (0.45, 0.35, 0.60),
    "cylinder": (0.40, 0.40, 0.60),
    "sphere": (0.54,) * 3,
    "beveled_crate": CRATE_SIZE,
}
PEDESTAL_HALF_HEIGHT = 0.16
RADIUS, TRACK = 0.0845, 0.34375


def build_model(
    native_pid=False,
    kind="box",
    randomize=False,
    pedestal=False,
    offset_mass=False,
    ground_randomize=False,
):
    """编译自由底盘和刚体搬运物。

    Args:
        native_pid: 使用原生引擎的速率受限 PID。
        kind: 物体碰撞形状。
        randomize: 让物体的摩擦系数覆盖臂甲的材质参数。
        pedestal: 加入可调高度的取物台。
        offset_mass: 支持物体系质心偏移。
        ground_randomize: 使用优先级独立控制地面接触的摩擦系数。

    Returns:
        MuJoCo 模型和双臂目标角速度上限 [12]（rad/s）。
    """
    robot = ET.parse(ASSETS / "robot_tactile.xml").getroot()
    scene = ET.parse(ASSETS / "scene_tactile.xml").getroot()
    robot.find("compiler").set("meshdir", str(ASSETS / "meshes"))
    for mesh in robot.findall(".//mesh[@file]"):
        mesh.set("file", Path(mesh.get("file")).name)
    if ground_randomize:
        # 地面优先级高于物体与轮胎，接地摩擦独立于臂甲夹持材料。
        scene.find("worldbody/geom[@name='floor']").set("priority", "2")
    for geom in scene.find("worldbody"):
        robot.find("worldbody").insert(0, geom)
    robot.find("asset").extend(scene.find("asset"))
    for tag in ("statistic", "visual"):
        robot.append(scene.find(tag))
    # 触点是无质量的可视标记，训练不读取；裁去可节省每步 1072 个坐标变换。
    for body in robot.iter("body"):
        for site in body.findall("site"):
            body.remove(site)
    if pedestal:
        stand = ET.SubElement(
            robot.find("worldbody"),
            "body",
            name="pedestal_body",
            mocap="true",
            pos="2 2 .16",
        )
        ET.SubElement(
            stand,
            "geom",
            name="pickup_pedestal",
            type="cylinder",
            size=f".13 {PEDESTAL_HALF_HEIGHT}",
            friction="1.0 .006 .0002",
            rgba=".35 .38 .46 1",
        )
    box = ET.SubElement(robot.find("worldbody"), "body", name="box", pos="0 -0.8 0.3")
    ET.SubElement(box, "freejoint", name="box_joint")
    dims = np.asarray(DIMENSIONS[kind])
    half = dims / 2
    shape_size = (
        half if kind == "box" else (half[[0, 2]] if kind == "cylinder" else half[:1])
    )
    inert = (np.sum(dims**2) - dims**2) / 12
    if kind == "cylinder":
        inert = np.array(
            [(3 * half[0] ** 2 + dims[2] ** 2) / 12] * 2 + [half[0] ** 2 / 2]
        )
    elif kind == "sphere":
        inert = np.repeat(0.4 * half[0] ** 2, 3)
    if kind == "beveled_crate":
        vertices, triangles, inert = hull()
        ET.SubElement(
            robot.find("asset"),
            "mesh",
            name=kind,
            vertex=" ".join(map(str, vertices.flatten())),
            face=" ".join(map(str, triangles.flatten())),
        )
    ET.SubElement(
        box,
        "inertial",
        # 偏心模式须在编译时启用完整的自由刚体变换。
        pos=".001 0 0" if offset_mass else "0 0 0",
        mass="1",
        diaginertia=" ".join(map(str, inert)),
    )
    cargo = ET.SubElement(
        box,
        "geom",
        name="carton",
        type="mesh" if kind == "beveled_crate" else kind,
        priority=str(int(randomize)),
        friction=".8 .005 .0001",
        rgba=".72 .41 .17 1",
    )
    if kind == "beveled_crate":
        cargo.set("mesh", kind)
    else:
        cargo.set("size", " ".join(map(str, shape_size)))
    rates = []
    for actuator in robot.findall("actuator/pid"):
        rates.append(float(actuator.attrib["slewmax"]))
        if not native_pid:
            actuator.tag = "position"
            for key in ("input", "slewmax"):
                del actuator.attrib[key]
    model = mujoco.MjModel.from_xml_string(ET.tostring(robot, encoding="unicode"))
    return model, np.array(rates)


def wheels(v, w):
    """将前向速度（m/s）与逆时针角速度（rad/s）转为左右轮目标角速度。"""
    left, right = -(v - w * TRACK / 2) / RADIUS, (v + w * TRACK / 2) / RADIUS
    scale = np.maximum(1.0, np.maximum(np.abs(left), np.abs(right)) / 10)
    return left / scale, right / scale


def action_targets(actions, home, limits):
    """把 [B,14] 归一化动作转换为 12 个绝对角（rad）及底盘速度（m/s、rad/s）。"""
    import torch

    a = actions.clamp(-1, 1)
    span = torch.where(a[:, :12] >= 0, limits[:, 1] - home, home - limits[:, 0])
    return home + a[:, :12] * span, 0.35 * a[:, 12], 0.8 * a[:, 13]
