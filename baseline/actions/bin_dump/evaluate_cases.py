"""Run the complete fixed-policy matrix, retaining the physical results of failed cases."""
from dataclasses import asdict
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from cases import CASES
from run import rollout
from scene import make_model
from validation import RolloutCheck


def evaluate(case):
    model = make_model(case)
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    check = RolloutCheck(model, data)
    origin = data.body("bin").xpos.copy()
    local_ball = data.body("bin").xmat.reshape(3, 3).T @ (data.body("payload").xpos - origin)
    expected_origin = np.array([case.dx_m, -.48 + case.dy_m, .58 + case.dz_m])
    rotation = data.body("bin").xmat.reshape(3, 3)
    measured_yaw = np.degrees(np.arctan2(rotation[1, 0], rotation[0, 0]))
    if not (np.allclose(origin, expected_origin) and np.isclose(check.height, case.height_m)
            and np.isclose(measured_yaw, case.yaw_deg)
            and np.allclose(local_ball, [case.payload_x_m, 0., .045])
            and np.isclose(model.body("payload").mass[0], case.payload_mass_kg)):
        raise ValueError(f"Compiled geometry or initial state does not match {case.id}")
    status = rollout(model, data, check)
    result = check.result()
    result.update(status=status, success=bool(result["success"] and status == "finished"))
    return dict(**asdict(case), initial_bin_world_m=origin.tolist(), result=result)


def outcome(result):
    if result["success"]:
        return "通过"
    checks = result["checks"]
    notes = []
    if result["status"] != "finished":
        notes.append(result["status"])
    if not checks["exited_through_mouth"]:
        notes.append("球未从桶口完整排出")
    obstacle = result["first_payload_obstacle"]
    if obstacle:
        body = obstacle["geom"].split("/")[0]
        location = {"r_link2": "右大臂", "base_link": "底座", "body_base_link": "躯干"}.get(body, body)
        notes.append(f"出桶后碰{location}")
    if checks["exited_through_mouth"]:
        notes.append("最终入盘" if checks["settled_in_receiver"] else "未在盘内稳定")
    if result["final"]["tilt_deg"] > 8.:
        notes.append("末端倾角超过 8°")
    return "失败 · " + "，".join(notes or [k for k, v in checks.items() if not v])


def write_report(cases):
    report = dict(version="2.2", mujoco=mj.__version__, policy="2.1",
                  nominal_bin_world_m=[0., -.48, .58], cases=cases,
                  passed=sum(record["result"]["success"] for record in cases), total=len(cases))
    path = Path(__file__).resolve().parent / "results/cases/summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    lines = [
        "# 前臂倾倒工况与三视图 GIF",
        "",
        f"同一条轨迹完成 {len(cases)} 个 MuJoCo 工况，其中 {report['passed']} 个通过全部 15 项检查。"
        "点击工况名称可播放该回合的正视、侧视和俯视同步动画。[全部工况总览](../three_views.gif)",
        "",
        "桶高为外部几何高度。Δx、Δy、Δz 均相对于标称桶底中心 (0, −480, 580) mm，"
        "+x 指向机器人左侧，+y 指向机器人后方，+z 向上。球的位置使用桶自身坐标。",
        "",
        "| 工况及完整 GIF | 桶高 mm | Δx / Δy / Δz (mm) | 偏航 ° | 球 x (mm) / 质量 (g) | 最大朝盘倾角 | 验收 |",
        "| --- | ---: | --- | ---: | --- | ---: | --- |",
    ]
    for c in cases:
        offset = " / ".join(str(round(1000*c[k])) for k in ("dx_m", "dy_m", "dz_m"))
        r = c["result"]
        lines.append(f"| [{c['label']}]({c['id']}.gif) | {1000*c['height_m']:.0f} | {offset} | "
                     f"{c['yaw_deg']:g} | {1000*c['payload_x_m']:.0f} / {1000*c['payload_mass_kg']:.0f} | "
                     f"{r['max_forward_tilt_deg']:.1f}° | {outcome(r)} |")
    lines += ["", "承桶台仅在升高工况中改变高度。各桶的质量、宽深和侧凸台离桶底的高度固定，"
              "接收盘和机器人初始位姿固定。逐物理步的接触、越口、回正及失败记录见 [summary.json](summary.json)。"]
    (path.parent / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{report['passed']}/{report['total']} passed. {path}")


def main():
    cases = []
    for case in CASES:
        record = evaluate(case)
        cases.append(record)
        print(case.id, record["result"]["status"], outcome(record["result"]), flush=True)
    write_report(cases)


if __name__ == "__main__":
    main()
