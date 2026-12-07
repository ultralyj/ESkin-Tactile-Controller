"""用开发搬运场景标定前臂甲夹持点、深度及远端避让姿态。"""

import argparse
import json
from pathlib import Path

import torch
from rsl_rl.utils import resolve_callable

from .deployment import load_policy
from .env import BoxEnv
from .evaluate import unseen_cases
from .evaluate_domains import scenarios
from .objects import KINDS, DIMENSIONS
import math


@torch.inference_mode()
def fit(
    checkpoint,
    output,
    offset=0,
    initial=None,
    rounds=3,
    candidates=None,
    case_skip=4800,
    object_kind=None,
):
    """固定种子 42，每种姿态在 32 个共同场景中完成闭环仿真。

    Args:
        checkpoint: 作为运动规划先验的可信策略或部署配置。
        output: 输出搜索结果的 JSON 路径。
        offset: Sobol 姿态采样跳过的行数。
        initial: 可选的已标定姿态 JSON。
        rounds: 在独立开发场景上筛选的轮数。
        candidates: 可选开发候选列表，JSON 含 64 行六维或十五维完整姿态。
        case_skip: 评估场景在种子 42 的 Sobol 序列中的起始偏移。
        object_kind: 选择带起始和目标倾角及物理随机化的开发场景。

    """
    state = load_policy(checkpoint)
    cfg = state["config"]
    env = BoxEnv(
        2048,
        seed=42,
        kind=object_kind or "box",
        adaptive=bool(object_kind),
        primitives=bool(object_kind),
        randomize=bool(object_kind),
        auto_reset=False,
        geometry="cartesian",
        alignment_reward=True,
        monitor_contacts=True,
        grasp_profile=cfg["env"]["grasp_profile"],
        armor_profile=[0.12, 0.06, 0, 0.05, 1.5, 2.2],
    )
    opts = dict(cfg["ppo"]["actor"])
    kind = resolve_callable(opts.pop("class_name"))
    actor = kind(
        env.get_observations(), cfg["ppo"]["obs_groups"], "actor", 14, **opts
    ).to(env.device)
    actor.load_state_dict(state["algorithm"]["actor_state_dict"])
    actor.eval()
    lo = env.ready.new_tensor([0.012, -0.005, -0.065, -0.03, -2.85, 0.85])
    hi = env.ready.new_tensor([0.185, 0.22, 0.12, 0.10, 0.25, 2.85])
    seq = torch.quasirandom.SobolEngine(6, scramble=True, seed=42)
    if offset:
        seq.fast_forward(offset)
    elite = (
        []
        if initial is None
        else json.loads(Path(initial).read_text())["rounds"][-1][:5]
    )
    fixed = None
    if candidates is not None:
        fixed = env.ready.new_tensor(json.loads(Path(candidates).read_text()))
        if fixed.shape not in ((64, 6), (64, 15), (64, 29)):
            raise ValueError(
                "需要 64 行同长度姿态，可在十五维盔甲配置前追加十四维运输参数"
            )
    history = []
    for r in range(rounds):
        profiles = fixed
        if profiles is None:
            u = seq.draw(64).to(env.device)
            profiles = lo + (hi - lo) * u
            for j, parent in enumerate(elite[:5]):
                start = 9 * j
                center = env.ready.new_tensor(parent["profile"])
                profiles[start : start + 9] = (
                    center
                    + (u[start : start + 9] - 0.5)
                    * (hi - lo)
                    * (0.40 if r < 2 else 0.23)
                ).clamp(lo, hi)
                profiles[start] = center
        batch = profiles.repeat_interleave(32, dim=0)
        if batch.shape[1] == 29:
            env.feedback.use_grasp_profile(batch[:, :14])
            batch = batch[:, 14:]
        env.feedback.use_armor(batch)
        if object_kind:
            source, _ = scenarios(env, case_skip + 2048 * r)
            sample = slice(0, 32)
        else:
            source = unseen_cases(env, skip=case_skip + 96 * r)
            sample = slice(32, 64)
        cases = tuple(x[sample].repeat((64,) + (1,) * (x.ndim - 1)) for x in source)
        env.reset(env.ids, cases)
        if object_kind:
            p = env.p
            mass = p.fields["body_mass"][:32, p.box].repeat(64)
            density_scale = mass * math.prod(DIMENSIONS[object_kind]) / cases[0].prod(1)
            friction = p.fields["geom_friction"][:32, p.geom].repeat(64, 1)
            slew = (p.rates[:32, :1] / p.nominal_rates[:1]).repeat(64, 1)
            p.resize(env.ids, cases[0], density_scale, friction, slew)
        env.template.copy_(env.template[:32].repeat(64, 1, 1))
        env._set_goal(
            env.ids, env.target_world[:32].repeat(64, 1, 1), cases[3], cases[4]
        )
        obs = env.get_observations()
        done = env.held.clone()
        hit, tip, carried, prev_air = (done.clone() for _ in range(4))
        count, bilateral, area, progress_best = (
            torch.zeros_like(env.max_height) for _ in range(4)
        )
        accum = env.p.armor.tensor.clone().zero_()
        streak = env.streak.clone()
        takeoff = cases[1][:, :2].clone()
        axis = torch.nn.functional.normalize(cases[3][:, :2] - takeoff, dim=1)
        weight = env.p.fields["body_mass"][:, env.p.box] * 9.81
        for _ in range(env.max_episode_length):
            obs, _, terminal, extra = env.step(actor(obs))
            m = extra["metrics"]
            active = ~done
            air = m["height_m"] > 0.05
            valid = active & air
            load = env.p.armor.tensor
            xy = env.p.pos[:, env.p.box, :2]
            takeoff = torch.where((air & ~prev_air)[:, None], xy, takeoff)
            progress = ((xy - takeoff) * axis).sum(1)
            streak = torch.where(air & (env.streak > 0), streak + 1, 0)
            carried |= active & (streak >= 25) & (progress >= 0.5) & ~env.tipped
            hit |= active & m["chassis_hit"].bool()
            tip |= active & (load[:, 5, 0] > 0)
            accum += valid[:, None, None] * load
            count += valid
            dual = (load[:, 0, 0] + load[:, 2, 0] > 2e-5) & (
                load[:, 1, 0] + load[:, 3, 0] > 2e-5
            )
            bilateral += valid * dual
            area += valid * m["armor_area_cm2"]
            progress_best = torch.maximum(
                progress_best,
                torch.where(valid & dual & ~tip & ~hit, progress.clamp(0, 1), 0),
            )
            done |= terminal
            prev_air = air
        if env.p.history_t.any() or not torch.isfinite(env.p.q).all():
            raise RuntimeError("开发场景物理缓冲区溢出或出现非有限状态")
        duty = bilateral / count.clamp_min(1)
        share = accum[:, :5, 0].sum(1) / accum[:, :8, 0].sum(1).clamp_min(1e-8)
        support = accum[:, :5, 1].sum(1) / (0.02 * weight * count.clamp_min(1))
        clean = ~tip & ~hit
        held = clean & (duty >= 0.9) & (share >= 0.9) & (support >= 0.8)
        armor_carry = held & carried
        score = (
            (55 if candidates is not None else 8) * armor_carry
            + 1.4 * held
            + progress_best * 1.5
            + 0.6 * duty
            + 0.45 * support.clamp(0, 1)
            + 0.10 * area / count.clamp_min(1)
            + 0.65 * carried
            - 1.2 * tip
            - 1.4 * hit
        )
        columns = dict(
            score=score,
            armor_carry=armor_carry,
            carried=carried,
            endpoint=tip,
            chassis=hit,
            air=(count > 0),
            armor_supported=held,
            coverage=area / count.clamp_min(1),
            bilateral=duty,
            armor_share=share,
            support=support,
        )
        stats = {
            k: v.float().reshape(64, 32).mean(1).tolist() for k, v in columns.items()
        }
        rows = [
            dict(profile=a, **{k: v[i] for k, v in stats.items()})
            for i, a in enumerate(profiles.tolist())
        ]
        rows.sort(key=lambda x: x["score"], reverse=True)
        history.append(rows)
        elite = rows[:5]
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(dict(profile=rows[0]["profile"], rounds=history), indent=2)
        )
        print(json.dumps(rows[:2]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--initial", type=Path)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--candidates", type=Path)
    p.add_argument("--case-skip", type=int, default=4800)
    p.add_argument("--kind", choices=KINDS)
    a = p.parse_args()
    fit(
        a.checkpoint,
        a.out,
        a.offset,
        a.initial,
        a.rounds,
        a.candidates,
        a.case_skip,
        a.kind,
    )
