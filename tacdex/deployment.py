"""将已训练的检查点和仿真中标定的放置参数绑定为可复现的部署配置。"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import torch

from . import source_revision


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
    if spec.get("format") != "tacdex-box-controller-v1":
        raise ValueError("部署配置格式无法识别")
    checkpoint = path.parent / spec["checkpoint"]
    with checkpoint.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != spec["sha256"]:
            raise ValueError("部署配置与检查点校验值不一致")
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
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


def export(checkpoint, fit, output):
    """绑定指定权重与开发场景中选定的十四维控制参数，写入部署 JSON。

    Args:
        checkpoint: 以十维夹持及运输参数训练的可信检查点。
        fit: 搜索或标定输出的 JSON，profile 字段含十四个控制参数。
        output: 输出配置路径。权重沿用原文件，配置内保存相对位置。
    """
    checkpoint, fit, output = map(Path, (checkpoint, fit, output))
    output.parent.mkdir(exist_ok=True, parents=True)
    with checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    spec = dict(
        format="tacdex-box-controller-v1",
        checkpoint=os.path.relpath(checkpoint, output.parent),
        sha256=digest,
        grasp_profile=json.loads(fit.read_text())["profile"],
        calibration_git=source_revision(),
    )
    tmp = output.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(spec, indent=2) + "\n")
    try:
        load_policy(tmp)
        os.replace(tmp, output)
    finally:
        tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("fit", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    export(args.checkpoint, args.fit, args.out)
