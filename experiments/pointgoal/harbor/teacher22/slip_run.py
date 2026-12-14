"""PointGoal v2.2.4. Shared-prefix branches or independent full starts, one GPU."""
import argparse
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch
import warp as wp

from harbor.pointgoal.core import load, sha, write_json
from harbor.pointgoal.environment import make_cases
from harbor.pointgoal.evaluation import _score
from tacdex.armor_metrics import GROUPS
from tacdex.objects import sample_surface
from .compare import CASES, DEV
from .loaded_model import prepare
from .pilot import summarize
from .slip import (CARRY_RATES, CLOSE_M, LOWER_M, PROFILES, RETRACT_M, configure_grasp,
                   grip_step, rate_step)

OLD = Path(__file__).resolve().parents[1]/"runs/teacher22-loaded01"


def fork_tensors(env, obs):
    """Only persistent per-world inputs. The next mjw.step rebuilds the contact
    and constraint pools from these states, before they are read by sensors.
    Never copy pool indices or world ids between worlds.
    """
    p = env.p
    arrays = [p.q, p.v, p.ctrl, p.targets, p.pos, p.rot, p.armor.tensor,
              p.grasp.hit_t, p.grasp.sides_t, p.grasp.area_t, p.touch_forces]
    for obj, names in ((p.d, "time qacc_warmstart qacc act history qfrc_applied xfrc_applied"),
                       (p.skin, "accum xyz norm force ticks"), (p.grasp, "cells")):
        for name in names.split():
            value = getattr(obj, name, None)
            if value is not None and all(value.shape):
                arrays.append(wp.to_torch(value))
    for obj in (env, env.feedback):
        for key, x in vars(obj).items():
            if (key != "ids" and isinstance(x, torch.Tensor) and x.ndim
                    and x.shape[0] == env.num_envs and x.stride(0) != 0):
                arrays.append(x)
    arrays.extend(obs.values())
    seen = set()
    for x in arrays:
        if x.data_ptr() not in seen and x.stride(0) != 0:
            if x.shape[0] != env.num_envs:
                raise ValueError(x.shape)
            seen.add(x.data_ptr())
            yield x


def branch(env, obs, ids, n, k):
    src = ids.repeat(k-1)
    dst = src + torch.arange(1, k, device=ids.device).repeat_interleave(len(ids))*n
    checks = []
    for x in fork_tensors(env, obs):
        value = x.index_select(0, src)
        x.index_copy_(0, dst, value)
        checks.append((x.index_select(0, dst) == value).all())
    if not torch.stack(checks).all():
        raise ValueError("State copy failed")
    return len(checks)


def setup(env, n, k, seed):
    cases, tasks = make_cases(n, seed, "box", "dev", env.device)
    for slab in env.ids.split(n):
        env.rng.manual_seed(seed+10_000_000)
        env.reset(slab, cases)
    env.rng.manual_seed(seed+20_000_000)
    for x in [env.p.q, env.target_world, env.score_world, env.template, *env.p.fields.values()]:
        torch.testing.assert_close(x, x[:n].repeat((k,)+(1,)*(x.ndim-1)), atol=0, rtol=0)
    return cases, tasks


@torch.inference_mode()
def run(env, actor, out, modes, seed, fork, steps, dev):
    k, n, p = len(modes), CASES, env.p
    start = time.perf_counter()
    actor.load_state_dict(load(OLD/f"{seed}-F.pt"), strict=True)
    actor.eval()
    cases, tasks = setup(env, n, k, dev)
    def shared_cloud(kind, size, generator):
        return sample_surface(kind, size[:n], generator=generator).repeat(k, 1, 1)

    def pose():
        return torch.cat((p.pos[:, p.box], p.rot[:, p.box].flatten(1)), 1)

    err, _ = env._error(env.ids)
    static = dict(initial_error_m=err, initial_pose=pose(), initial_qpos=p.q.clone(),
                  size=env.size, goal=env.goal, rotation=env.goal_rot, start=cases[1].repeat(k, 1),
                  yaw=cases[2].repeat(k), scoring_points=env.template, scoring_goal=env.score_world,
                  target_world=env.target_world, shown_target_world=env.target_world)
    profile = p.q.new_tensor([PROFILES[m] for m in modes]).repeat_interleave(n, 0)
    rates = p.q.new_tensor([CARRY_RATES.get(m, (-1., 0.)) for m in modes]).repeat_interleave(n, 0)
    state = p.q.new_zeros((env.num_envs, 3))
    fork_at = torch.full_like(env.ids[:n], -1)
    ended = torch.full_like(env.ids, steps)
    active = torch.ones_like(ended, dtype=torch.bool)
    invalid = torch.zeros_like(active)
    linked = torch.full_like(fork_at, fork, dtype=torch.bool)
    trace = {}
    count = 0
    with patch("tacdex.env.sample_surface", shared_cloud):
        obs = env.get_observations()
        for step in range(steps):
            if fork:
                first = (linked & obs["supported"][:n, 0] & active[:n]).nonzero().flatten()
                if len(first):
                    count = branch(env, obs, first, n, k)
                    fork_at[first] = step
                    linked[first] = False
            # Unforked rows share the reference history. Speculative sibling
            # states have no bearing on the decision to branch or on scores.
            baseline = actor(obs)
            if fork and len(first):
                selected = baseline.view(k, n, -1)[:, first]
                torch.testing.assert_close(selected, selected[:1].expand_as(selected), rtol=0, atol=1e-6)
            arms = p.armor.tensor[:, :2] + p.armor.tensor[:, 2:4]
            normal = arms[:, :, 0]/.02
            sign = env.feedback.forearm_rotation[:, :, 2, 0].sign()
            action, new_state, engaged = grip_step(baseline, obs, env.ready, p.limits, state,
                                                    profile, normal, sign)
            action = rate_step(action, obs, env.ready, p.limits, rates, engaged)
            shared = linked.repeat(k)
            state = torch.where(shared[:, None], 0., new_state)
            action = torch.where(shared[:, None], baseline, action)
            changed = (action[:, :12]-baseline[:, :12]).abs().amax(1)
            invalid |= (action[:, 12:] != baseline[:, 12:]).any(1) | ((changed > 0) & ~engaged)
            invalid |= (~torch.isfinite(action).all(1)) | ((state[:, 0] == 0) & (changed > 0))
            before = dict(delta=changed, grip=state, arm_reference=baseline[:, :12],
                          chassis_reference=baseline[:, 12:], carry=obs["context"][:, 4].clone(),
                          slip=obs["teacher"][:, 19:21].clone(), speed=obs["physical"][:, 18:20].norm(dim=1),
                          tracking=obs["physical"][:, 58:70].abs().amax(1),
                          prior_load=obs["supported"][:, 0].clone())
            obs, _, done, extra = env.step(action)
            m = extra["metrics"]
            invalid |= p.history_t.bool() | ~torch.isfinite(p.q).all(1) | ~torch.isfinite(m["error_m"])
            tips = obs["kinematics"][:, :6].reshape(-1, 2, 3)
            # The kinematic pad frame uses a nominal base height of 0.25 m.
            pad_z = tips[:, :, 2] - obs["context"][:, 7:8]
            sample = dict(**before, pad_z=pad_z, box_pose_50hz=pose(), error_m=m["error_m"],
                          height_m=m["height_m"], armor_impulse_Ns=p.armor.tensor,
                          chassis_hit_50hz=m["chassis_hit"].bool(), wrist_end_N=m["wrist_end_N"],
                          dropped=m["dropped"], tipped=m["tipped"], qpos=p.q,
                          applied_action_50hz=m["applied_action"], armor_area_cm2=m["armor_area_cm2"])
            for name, x in sample.items():
                if step == 0:
                    trace[name] = x.new_empty((steps, *x.shape))
                trace[name][step].copy_(x)
            done = torch.where(shared, done[:n].repeat(k), done)
            ended = torch.where(active & done, step+1, ended)
            active &= ~done
            if (step+1) % 200 == 0:
                print(seed, step+1, "forks", int((fork_at >= 0).sum()), "elapsed",
                      round(time.perf_counter()-start, 1), flush=True)
    if invalid.any() or (steps == 1000 and active.any()):
        raise RuntimeError("Bad rollout, leaked control, overflow or missing terminal")
    static["steps"] = ended
    index = fork_at.cpu().numpy()
    prefix = np.arange(steps)[:, None] < np.where(index < 0, steps, index)
    summary = {}
    for j, mode in enumerate(modes):
        rows = slice(j*n, (j+1)*n)
        data = {name: x[rows].cpu().numpy() for name, x in static.items()}
        for name, x in trace.items():
            arr = x[:, rows].cpu().numpy()
            if fork and j:
                arr[prefix] = x[:, :n].cpu().numpy()[prefix]
            data[name] = arr
        result = _score(data, tasks, "box")
        hits = np.array([r["success"] for r in result])
        data.update(task=np.asarray(tasks), split="dev", kind="box", seed=dev,
                    shown_case=np.arange(n), success=hits, successes=np.flatnonzero(hits),
                    failures=np.flatnonzero(~hits), load_groups=np.asarray(GROUPS),
                    min_error_m=np.array([r["min_error_m"] for r in result]), fork_at=index)
        tag = f"{seed}-{mode}"
        write_json(out/(tag+".json"), result)
        np.savez_compressed(out/(tag+".npz"), **data)
        summary[mode] = {t: summarize([r for r in result if t == "all" or r["task"] == t])
                         for t in ("all", "Air", "Lift", "Ground")}
        print(tag, summary[mode]["all"], summary[mode]["Air"], flush=True)
    write_json(out/f"{seed}-summary.json", dict(results=summary, fork_tensors=count,
               fork_count=int((index >= 0).sum()), seconds=time.perf_counter()-start))


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("out", type=Path)
    cli.add_argument("--modes", nargs="+", default=["F", "repeat", *CARRY_RATES], choices=PROFILES)
    cli.add_argument("--seeds", nargs="+", type=int, default=[303])
    cli.add_argument("--dev", type=int, default=DEV)
    cli.add_argument("--independent", action="store_true")
    args = cli.parse_args()
    if not args.independent and any(m in LOWER_M for m in args.modes):
        cli.error("Changing the grasp height requires --independent ground starts")
    if args.modes[0] != "F" or len(set(args.modes)) != len(args.modes):
        raise ValueError("Provide unique modes starting with F")
    out = args.out
    out.mkdir(parents=True)
    device = torch.cuda.get_device_name()
    if "4060" not in device:
        raise ValueError(device)
    src = Path(__file__).parent
    files = ["slip.py", "slip_run.py", "loaded_model.py", "../pointgoal/evaluation.py",
             "../pointgoal/environment.py", "../../tacdex/cartesian.py", "../../tacdex/physics.py"]
    write_json(out/"spec.json", dict(version="2.2.4", device=device, fork=not args.independent,
               seeds=args.seeds, dev=args.dev, cases=CASES, steps=1000, modes=args.modes,
               profiles=PROFILES, lower_m=LOWER_M, retract_m=RETRACT_M, close_m=CLOSE_M, rates=CARRY_RATES,
               weights={s: sha(OLD/f"{s}-F.pt") for s in args.seeds},
               sources={f:sha(src/f) for f in files}))
    env, alg, _ = prepare(CASES*len(args.modes), args.dev, False, "F")
    configure_grasp(env.feedback, args.modes, CASES)
    for seed in args.seeds:
        run(env, alg.get_policy(), out, args.modes, seed, not args.independent, 1000, args.dev)


if __name__ == "__main__":
    main()
