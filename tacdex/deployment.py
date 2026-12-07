"""将已训练的检查点和仿真中标定的放置参数绑定为可复现的部署配置。"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from . import source_revision


# 种子 42 的独立开发集选出的参数。前六项用于夹持，后四项用于运输。
CARRY_PROFILE = (
    0.08618542551994324,
    0.09364044666290283,
    0.02540292777121067,
    0.010713860392570496,
    0.4100038409233093,
    1.2146625518798828,
    0.36000001430511475,
    0.803870677947998,
    0.9774471521377563,
    0.043082233518362045,
)
PLACEMENT_PROFILE = (
    0.10755539685487747,
    0.5449173450469971,
    0.2782323658466339,
    0.6103920936584473,
)


# 前臂甲位置与腕端回折的训练姿态（m、rad）。末段九项的单位见 use_armor。
ARMOR_TRAIN_POSE = (
    0.05818315968,
    0.11475518346,
    0.08176382631,
    0.09973462671,
    -1.72252643108,
    2.604616642,
)
ARMOR_ALIGNMENT = (
    0.09000000358,
    0.69579446316,
    0.58814018965,
    0.70661818981,
    0.99893277884,
    -0.9776328802,
    2.06511235237,
    0.00890526827,
    -0.10046888888,
)
# 256 个独立开发搬运场景中标定的六维姿态，优先降低腕端和底盘事件。
ARMOR_CARRY_POSE = (
    0.022712737321853638,
    0.06531379371881485,
    0.0705028772354126,
    0.08555179834365845,
    -2.1114115715026855,
    3.037595272064209,
)


# 在 192 个开发场景冻结。依次是十四项抓持与底盘参数、十五项前臂甲与到位参数。
ARMOR_PLACEMENT_CALIBRATION = (
    0.08618542551994324,
    0.09364044666290283,
    0.02540292777121067,
    0.010713860392570496,
    0.4100038409233093,
    1.2146625518798828,
    0.36000001430511475,
    0.803870677947998,
    0.9774471521377563,
    0.043082233518362045,
    0.1262466460466385,
    0.5449173450469971,
    0.2782323658466339,
    0.6103920936584473,
    0.022712737321853638,
    0.06531379371881485,
    0.0705028772354126,
    0.08555179834365845,
    -2.1114115715026855,
    3.037595272064209,
    0.08241350948810577,
    0.7116561532020569,
    1.2681043148040771,
    1.459574580192566,
    0.7470000386238098,
    0.6481200456619263,
    2.2775230407714844,
    0.019237130880355835,
    0.061982832849025726,
)


ARMOR_MOTION_DAMPING = (
    0.13075678050518036,
    0.06387681514024734,
    0.21238580346107483,
    0.7875890135765076,
    0.04371050372719765,
    0.04239410534501076,
)


def load_policy(path):
    """读取可信检查点，或由部署 JSON 指定的同一份权重和控制参数。

    Args:
        path: 检查点路径，或含相对检查点路径、SHA-256 和控制参数的 JSON。

    Returns:
        PyTorch 检查点字典。独立部署配置仅在内存中覆盖夹持参数。
    """
    path = Path(path)
    if path.suffix.lower() != ".json":
        return torch.load(path, map_location="cpu", weights_only=False)
    spec = json.loads(path.read_text())
    if spec.get("format") not in (
        "tacdex-box-controller-v1",
        "tacdex-armor-controller-v1",
        "tacdex-armor-placement-v1",
    ):
        raise ValueError("部署配置格式无法识别")
    checkpoint = path.parent / spec["checkpoint"]
    with checkpoint.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != spec["sha256"]:
            raise ValueError("部署配置与检查点校验值不一致")
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if spec["format"] == "tacdex-armor-placement-v1":
        env = state["config"]["env"]
        grasp = spec["grasp_profile"]
        armor = spec["armor_profile"]
        if (
            env.get("geometry") != "cartesian"
            or len(env.get("grasp_profile") or []) != 14
            or len(env.get("armor_profile") or []) != 15
            or len(grasp) != 14
            or len(armor) != 15
            or not all(math.isfinite(x) for x in (*grasp, *armor))
        ):
            raise ValueError("末段标定需要十四维夹持、十五维盔甲参数及对应的权重")
        env.update(grasp_profile=grasp, armor_profile=armor)
        if "armor_motion_damping" in spec:
            env["armor_motion_damping"] = spec["armor_motion_damping"]
        return state
    if spec["format"] == "tacdex-armor-controller-v1":
        env = state["config"]["env"]
        trained = env.get("armor_profile") or []
        calibrated = spec["armor_profile"]
        if (
            len(trained) != 15
            or len(calibrated) != 15
            or not all(math.isfinite(x) for x in calibrated)
            or not all(
                math.isclose(x, y, abs_tol=1e-6)
                for x, y in zip(trained[6:], calibrated[6:])
            )
        ):
            raise ValueError("盔甲标定须来自同一末段控制器，只允许调整六维抱持姿态")
        env["armor_profile"] = calibrated
        return state
    profile = spec["grasp_profile"]
    if len(profile) != 14 or not all(math.isfinite(x) for x in profile):
        raise ValueError("放置标定需要十四个有限参数")
    trained = state["config"]["env"].get("grasp_profile", [])
    if len(trained) != 10 or not all(
        math.isclose(a, b, abs_tol=1e-6) for a, b in zip(trained, profile)
    ):
        raise ValueError("标定使用的夹持与运输参数和检查点不一致")
    state["config"]["env"]["grasp_profile"] = profile
    return state


def export(checkpoint, fit, output, armor=False, placement=False, motion=False):
    """将可信权重与开发场景中冻结的夹持或盔甲姿态绑定，写入部署 JSON。

    Args:
        checkpoint: 对应夹持或盔甲模式的可信检查点。
        fit: 可选标定 JSON，profile 为十四维放置配置或十五维盔甲配置。默认读取工程内冻结的参数。
        output: 输出配置路径。权重沿用原文件，配置内保存相对位置。
        armor: 从十五维开发集结果绑定前臂甲夹持姿态。
        placement: 同时绑定经复核的十四维运输和十五维盔甲配置。
        motion: 在末段标定基础上加入固定的点云速度阻尼。
    """
    checkpoint, output = Path(checkpoint), Path(output)
    defaults = (
        ARMOR_CARRY_POSE + ARMOR_ALIGNMENT
        if armor
        else CARRY_PROFILE + PLACEMENT_PROFILE
    )
    if placement or motion:
        defaults = ARMOR_PLACEMENT_CALIBRATION
    profile = (
        json.loads(Path(fit).read_text())["profile"]
        if fit is not None
        else list(defaults)
    )
    output.parent.mkdir(exist_ok=True, parents=True)
    with checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    spec = dict(
        format="tacdex-armor-controller-v1" if armor else "tacdex-box-controller-v1",
        checkpoint=os.path.relpath(checkpoint, output.parent),
        sha256=digest,
        calibration_git=source_revision(),
    )
    if placement or motion:
        spec.update(
            format="tacdex-armor-placement-v1",
            grasp_profile=profile[:14],
            armor_profile=profile[14:],
        )
        if motion:
            spec["armor_motion_damping"] = list(ARMOR_MOTION_DAMPING)
    else:
        spec["armor_profile" if armor else "grasp_profile"] = profile
    with NamedTemporaryFile(
        "w", dir=output.parent, suffix=".json", delete=False
    ) as stream:
        tmp = Path(stream.name)
        stream.write(json.dumps(spec, indent=2) + "\n")
    try:
        load_policy(tmp)
        tmp.chmod(checkpoint.stat().st_mode & 0o666)
        os.replace(tmp, output)
    finally:
        tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("fit", type=Path, nargs="?")
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--armor", action="store_true", help="绑定盔甲抓取姿态")
    mode.add_argument(
        "--placement-calibrated", action="store_true", help="绑定已验收的随机化末段参数"
    )
    mode.add_argument(
        "--motion-calibrated", action="store_true", help="绑定末段参数及点云速度阻尼"
    )
    args = parser.parse_args()
    export(
        args.checkpoint,
        args.fit,
        args.out,
        args.armor,
        args.placement_calibrated,
        args.motion_calibrated,
    )
