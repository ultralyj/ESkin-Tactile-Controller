"""Version 2.2 evaluation matrix. Offsets are relative to the nominal bin bottom."""
from dataclasses import dataclass
from math import cos, radians, sin


@dataclass(frozen=True)
class Case:
    id: str
    label: str
    height_m: float = .23
    dx_m: float = 0.
    dy_m: float = 0.
    dz_m: float = 0.
    yaw_deg: float = 0.
    payload_x_m: float = .065
    payload_mass_kg: float = .040


CASES = (
    Case("nominal", "标称"),
    Case("short", "矮桶", height_m=.19),
    Case("tall", "高桶", height_m=.27),
    Case("offset_left", "左移", dx_m=.010),
    Case("offset_right", "右移", dx_m=-.010),
    Case("offset_far", "远离机器人", dy_m=-.015),
    Case("offset_near", "靠近机器人", dy_m=.015),
    Case("raised", "承桶台升高", dz_m=.020),
    Case("yaw", "桶身偏航", yaw_deg=5.),
    Case("centered", "球从桶中央出发", payload_x_m=0.),
    Case("outer_payload", "球靠近桶侧壁", payload_x_m=.080),
    Case("heavy", "载荷加倍", payload_mass_kg=.080),
    Case("short_diagonal", "矮桶斜移", height_m=.19, dx_m=.010, dy_m=-.010),
    Case("tall_diagonal_yaw", "高桶斜移并偏航", height_m=.27, dx_m=-.010,
         dy_m=.010, yaw_deg=-5.),
    Case("height_minus_2", "桶高减少 2 mm", height_m=.228),
    Case("height_plus_2", "桶高增加 2 mm", height_m=.232),
    Case("x_minus_2", "小幅横移", dx_m=-.002),
    Case("y_minus_2", "小幅纵移", dy_m=-.002),
)
BY_ID = {case.id: case for case in CASES}


def _set_axis(element, attribute, axis, value):
    values = element.get(attribute).split()
    values[axis] = str(value)
    element.set(attribute, " ".join(values))


def apply_case(objects, case):
    """Change the physical MJCF before compilation so that mass properties are recomputed."""
    bin_body = objects.find("body[@name='bin']")
    bx, by, bz = map(float, bin_body.get("pos").split())
    center = (bx + case.dx_m, by + case.dy_m, bz + case.dz_m)
    bin_body.set("pos", " ".join(map(str, center)))
    yaw = radians(case.yaw_deg)
    bin_body.set("quat", f"{cos(yaw/2)} 0 0 {sin(yaw/2)}")
    if case.height_m != CASES[0].height_m:
        for face in ("left", "right", "front", "back"):
            wall = bin_body.find(f"geom[@name='bin_{face}']")
            wall_bottom = float(wall.get("pos").split()[2]) - float(wall.get("size").split()[2])
            half_height = (case.height_m - wall_bottom) / 2
            _set_axis(wall, "size", 2, half_height)
            _set_axis(wall, "pos", 2, wall_bottom + half_height)
    if case.dz_m:
        stand = objects.find("geom[@name='stand']")
        for attribute in ("pos", "size"):
            z = float(stand.get(attribute).split()[2])
            _set_axis(stand, attribute, 2, z + case.dz_m/2)
    ball = objects.find("body[@name='payload']")
    start_z = float(ball.get("pos").split()[2]) + case.dz_m
    ball.set("pos", f"{center[0] + cos(yaw)*case.payload_x_m} "
                    f"{center[1] + sin(yaw)*case.payload_x_m} {start_z}")
    ball.find("geom").set("mass", str(case.payload_mass_kg))
