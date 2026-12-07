"""按全局 PPO 更新数管理检查点保留和视频录制。"""

import io
import os
from pathlib import Path
import subprocess
import sys

import torch

SAVE_EVERY = 500
KEEP = 3
VIDEO_EVERY = 200


def checkpoint_step(folder, iteration, state, wandb_dir=None):
    """原子保存一个周期检查点，再按数值迭代号保留最近三个。

    Args:
        folder: 当前实验的检查点目录。
        iteration: 全局累计 PPO 更新数，重启后继续计数。
        state: 策略、价值网络、优化器和训练配置。
        wandb_dir: W&B 运行文件目录；三个稳定槽位以硬链接复用数据。
    """
    if iteration <= 0 or iteration % SAVE_EVERY:
        return None
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"iter_{iteration:07d}.pt"
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)
    if wandb_dir:
        slots = Path(wandb_dir) / "checkpoints"
        slots.mkdir(parents=True, exist_ok=True)
        slot = slots / f"slot_{(iteration // SAVE_EVERY - 1) % KEEP + 1}.pt"
        link = slot.with_suffix(".tmp")
        link.unlink(missing_ok=True)
        os.link(path, link)
        os.replace(link, slot)
    files = sorted(
        (p for p in folder.glob("iter_*.pt") if p.stem[5:].isdigit()),
        key=lambda p: int(p.stem[5:]),
    )
    for old in files[:-KEEP]:
        # 一次续训可能新建 W&B 离线会话；同步轮换本实验旧会话中指向同一文件的硬链接。
        old_iteration = int(old.stem[5:])
        slot_id = (old_iteration // SAVE_EVERY - 1) % KEEP + 1
        pattern = f"wandb/*/files/checkpoints/slot_{slot_id}.pt"
        for copy in folder.parent.glob(pattern):
            if copy.exists() and copy.samefile(old):
                copy.unlink()
        old.unlink()
    return path


def record_step(
    folder,
    iteration,
    model,
    config,
    geometry=False,
    grasp_profile=None,
    armor_profile=None,
    primitives=False,
    adaptive=False,
    armor_motion_damping=None,
):
    """将本次更新后的 actor 通过内存传给独立渲染进程。"""
    if iteration <= 0 or iteration % VIDEO_EVERY:
        return None
    path = Path(folder) / f"iter_{iteration:07d}.mp4"
    buf = io.BytesIO()
    torch.save(
        dict(
            iteration=iteration,
            geometry=geometry,
            grasp_profile=grasp_profile,
            armor_profile=armor_profile,
            armor_motion_damping=armor_motion_damping,
            primitives=primitives,
            adaptive=adaptive,
            weights=model.state_dict(),
            actor_config=config["actor"],
            groups=config["obs_groups"],
        ),
        buf,
    )
    subprocess.run(
        [sys.executable, "-m", "tacdex.video", str(path)],
        input=buf.getvalue(),
        env={**os.environ, "MUJOCO_GL": "egl"},
        check=True,
    )
    return path
