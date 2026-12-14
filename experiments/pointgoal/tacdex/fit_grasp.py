"""同种子配对场景搜索停靠净空和双腕夹持参数，留出验收集独立。"""

import argparse
import json
from pathlib import Path

import torch
from rsl_rl.utils import resolve_callable

from .env import BoxEnv
from .evaluate import unseen_cases


@torch.inference_mode()
def run(checkpoint, destination, pose_file=None):
    """比较 32 组控制参数，每组共享 64 个开发场景。

    Args:
        checkpoint: 提供学习策略权重的可信检查点。
        destination: 保存参数和逐轮碰撞、覆盖与成功计数的 JSON 路径。
        pose_file: 上一阶段的搜索输出。六项夹持参数用于搜索运输参数，十项参数用于搜索末段放置参数。
    """
    torch.manual_seed(42)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    e = BoxEnv(
        2048,
        seed=42,
        auto_reset=False,
        geometry="cartesian",
        alignment_reward=True,
        monitor_contacts=True,
        grasp_profile=[0.10, 0, 0, 0, 0],
    )
    cfg = state["config"]["ppo"]
    opts = dict(cfg["actor"])
    kind = resolve_callable(opts.pop("class_name"))
    actor = kind(e.get_observations(), cfg["obs_groups"], "actor", 14, **opts).to(
        e.device
    )
    actor.load_state_dict(state["algorithm"]["actor_state_dict"])
    actor.eval()
    lower = e.ready.new_tensor([0.045, -0.085, -0.010, -0.025, -1.2, -1.45])
    upper = e.ready.new_tensor([0.105, 0.12, 0.038, 0.085, 1.2, 1.45])
    pose = None
    initial = [0.075, 0, 0, 0, 0, 0]
    skip = 384
    if pose_file is not None:
        pose = json.loads(pose_file.read_text())["profile"]
        if len(pose) == 6:
            lower = e.ready.new_tensor([0.19, 0.48, 0.35, 0.025])
            upper = e.ready.new_tensor([0.36, 1.0, 1.0, 0.2])
            initial = [0.30, 0.8, 0.65, 0.06]
            skip = 864
        elif len(pose) == 10:
            lower = e.ready.new_tensor([0.015, 0.28, 0.08, 0.45])
            upper = e.ready.new_tensor([0.125, 0.90, 0.28, 1.15])
            initial = [0.075, 0.5, 0.16, 0.75]
            skip = 2016
        else:
            raise ValueError("上一阶段输出应包含六项或十项控制参数")
    seq = torch.quasirandom.SobolEngine(len(initial), scramble=True, seed=42)
    indices = torch.cat(
        (torch.arange(16), torch.arange(32, 64), torch.arange(64, 80))
    ).to(e.device)
    best = None
    all_results = []
    for iteration in range(3):
        samples = seq.draw(32).to(e.device)
        profiles = lower + (upper - lower) * samples
        if best is not None:
            profiles[:24] = (
                best + (samples[:24] - 0.5) * (upper - lower) * 0.65
            ).clamp(lower, upper)
            profiles[0] = best
        else:
            profiles[0] = e.ready.new_tensor(initial)
        full_profiles = (
            profiles
            if pose is None
            else torch.cat((e.ready.new_tensor(pose).expand(32, -1), profiles), dim=1)
        )
        e.feedback.use_grasp_profile(full_profiles.repeat_interleave(64, dim=0))
        cases = tuple(
            x[indices].repeat((32,) + (1,) * (x.ndim - 1))
            for x in unseen_cases(e, skip=skip + 96 * iteration)
        )
        e.reset(e.ids, cases)
        e.template.copy_(e.template[:64].repeat(32, 1, 1))
        e._set_goal(e.ids, e.target_world[:64].repeat(32, 1, 1), cases[3], cases[4])
        obs = e.get_observations()
        yes = torch.zeros_like(e.held)
        done = yes.clone()
        collided = yes.clone()
        last_air = yes.clone()
        air_n = e.max_height.clone() * 0
        area_sum = air_n.clone()
        air_hold = e.streak.clone() * 0
        takeoff = cases[1][:, :2].clone()
        direction = torch.nn.functional.normalize(
            cases[3][:, :2] - cases[1][:, :2], dim=1
        )
        with torch.inference_mode():
            for _ in range(1000):
                obs, _, terminal, extra = e.step(actor(obs))
                m = extra["metrics"]
                active = ~done
                air = m["height_m"] > 0.05
                xy = e.p.pos[:, e.p.box, :2]
                takeoff = torch.where((air & ~last_air)[:, None], xy, takeoff)
                air_hold = torch.where(air & (e.streak > 0), air_hold + 1, 0)
                collided |= active & m["chassis_hit"].bool()
                yes |= (
                    active
                    & ~collided
                    & (air_hold >= 25)
                    & (((xy - takeoff) * direction).sum(1) >= 0.5)
                    & ~e.tipped
                )
                area_sum += active * air * m["bilateral_area_cm2"]
                air_n += active * air
                done |= terminal
                last_air = air
            if e.p.history_t.any() or not torch.isfinite(e.p.q).all():
                raise RuntimeError("搜索回合的物理状态无效")
        rows = []
        for i in range(32):
            ix = slice(64 * i, 64 * i + 64)
            carry = slice(64 * i + 16, 64 * i + 48)
            incidents = int(collided[ix].sum())
            success = int(yes[carry].sum())
            area = float((area_sum[carry] / air_n[carry].clamp_min(1)).mean())
            rows.append(
                dict(
                    profile=profiles[i].tolist(),
                    hit=incidents,
                    clear=success,
                    area_cm2=area,
                    score=2.5 * success + 2 * area - 1.4 * incidents,
                )
            )
        rows.sort(key=lambda r: r["score"], reverse=True)
        all_results.append(rows)
        best = e.ready.new_tensor(rows[0]["profile"])
        destination.parent.mkdir(exist_ok=True, parents=True)
        destination.write_text(
            json.dumps(
                dict(rounds=all_results, profile=(pose or []) + best.tolist()), indent=2
            )
        )
        print(json.dumps(rows[:3]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--pose", type=Path, help="上一阶段的夹持或运输配置 JSON")
    args = parser.parse_args()
    run(args.checkpoint, args.out, args.pose)
