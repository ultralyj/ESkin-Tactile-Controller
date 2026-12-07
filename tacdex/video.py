"""每 200 次更新，用独立环境录制确定性策略的完整回合。"""

import argparse
import io
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch


def record(payload, dest):
    """将一次真实闭环回放保存为 MP4，蓝色为当前观测，红色为固定目标。"""
    import mujoco
    from PIL import Image, ImageDraw
    from .env import BoxEnv
    from rsl_rl.utils import resolve_callable

    env = BoxEnv(
        1,
        seed=42,
        auto_reset=False,
        grasp_profile=payload.get("grasp_profile"),
        armor_profile=payload.get("armor_profile"),
        armor_motion_damping=payload.get("armor_motion_damping"),
        primitives=payload.get("primitives", False),
        adaptive=payload.get("adaptive", False),
        geometry=payload.get(
            "geometry", payload["actor_config"]["class_name"].endswith("CarryModel")
        ),
    )
    # 固定同一目标，便于按训练进度比较录像；策略只读取点云和本体状态。
    size = env.size.new_tensor([[0.45, 0.35, 0.60]])
    pos = size.new_tensor([[0.0, -1.05, 0.3001]])
    goal = size.new_tensor([[0.25, -1.25, 0.54]])
    rot = torch.eye(3, device=env.device).unsqueeze(0)
    env.reset(env.ids, (size, pos, size[:, 0] * 0, goal, rot))
    obs = env.get_observations()
    args = payload["actor_config"].copy()
    model_cls = resolve_callable(args.pop("class_name"))
    actor = model_cls(obs, payload["groups"], "actor", 14, **args).to(env.device)
    actor.load_state_dict(payload["weights"])
    actor.eval()
    # 先完整执行策略并复制每帧的真实观测，再创建 EGL 上下文渲染。
    frames = []
    with torch.inference_mode():
        for tick in range(env.max_episode_length):
            if tick % 2 == 0:
                frames.append(
                    (
                        tick,
                        env.p.q[0].cpu().numpy().copy(),
                        obs["cloud"][0, 0, :, :3].cpu().numpy().copy(),
                    )
                )
            obs, _, done, _ = env.step(actor(obs))
            if env.p.history_t.any() or not torch.isfinite(env.p.q).all():
                raise RuntimeError("录像回合出现约束溢出或非有限状态")
            if done.item():
                break
    m = env.p.host
    d = mujoco.MjData(m)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0, -0.70, 0.82]
    cam.distance, cam.azimuth, cam.elevation = 3.45, 30.0, -20.0
    dst = Path(dest)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp.mp4")
    sphere = mujoco.mjtGeom.mjGEOM_SPHERE
    identity = np.eye(3).reshape(-1)
    radius = np.full(3, 0.004)
    blue = np.array([0.1, 0.7, 1, 0.95], np.float32)
    red = np.array([1, 0.2, 0.1, 0.9], np.float32)
    target = env.target_world[0].cpu().numpy().astype(float)
    target_center = goal[0].cpu().numpy().astype(float)
    with (
        mujoco.Renderer(m, height=480, width=640) as renderer,
        subprocess.Popen(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                "640x480",
                "-r",
                "25",
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(tmp),
            ],
            stdin=subprocess.PIPE,
        ) as pipe,
    ):
        for tick, qpos, sample in frames:
            d.qpos[:] = qpos
            mujoco.mj_kinematics(m, d)
            renderer.update_scene(d, camera=cam)
            scene = renderer.scene
            r = d.xmat[env.p.base].reshape(3, 3)
            yaw = np.arctan2(r[1, 0], r[0, 0])
            c, s = np.cos(yaw), np.sin(yaw)
            frame = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
            current = sample @ frame.T + d.xpos[env.p.base]
            for pts, color in ((current, blue), (target, red)):
                for v in pts:
                    g = scene.geoms[scene.ngeom]
                    mujoco.mjv_initGeom(g, sphere, radius, v, identity, color)
                    scene.ngeom += 1
            for axis, color in zip(np.eye(3), np.eye(3)):
                g = scene.geoms[scene.ngeom]
                mujoco.mjv_initGeom(
                    g,
                    mujoco.mjtGeom.mjGEOM_CAPSULE,
                    np.zeros(3),
                    np.zeros(3),
                    identity,
                    np.r_[color, 1].astype(np.float32),
                )
                origin = target_center
                mujoco.mjv_connector(
                    g,
                    mujoco.mjtGeom.mjGEOM_CAPSULE,
                    0.002,
                    origin,
                    origin + 0.08 * axis,
                )
                scene.ngeom += 1
            im = Image.fromarray(renderer.render())
            ImageDraw.Draw(im).text(
                (10, 10),
                f"iter {payload['iteration']}   {tick / 50:.2f}s   blue: current    red: goal",
                fill="white",
                stroke_width=1,
                stroke_fill="black",
            )
            pipe.stdin.write(np.asarray(im).tobytes())
        pipe.stdin.close()
        if pipe.wait() != 0:
            raise RuntimeError("ffmpeg 录像未完成")
    tmp.replace(dst)


if __name__ == "__main__":
    os.environ.setdefault("MUJOCO_GL", "egl")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    out = parser.parse_args().output
    checkpoint = torch.load(
        io.BytesIO(sys.stdin.buffer.read()), map_location="cpu", weights_only=False
    )
    record(checkpoint, out)
