"""PointGoal v2.1 paired closed-loop tests. The first point-distance hit ends a case."""

from pathlib import Path

import numpy as np
import torch

from tacdex.armor_metrics import GROUPS
from .environment import make_cases


SEEDS = {"dev": 171121, "test": 213493, "size": 321143, "cylinder": 391063,
         "swap": 490403, "wrong": 490403}


def _angle_deg(actual, target, kind):
    """Minimum geodesic error under the same symmetries as the private score."""
    relative = actual.astype(np.float64).T @ target.astype(np.float64)
    if kind == "cylinder":
        cosine = abs(relative[2, 2])
    else:
        signs = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
        cosine = ((signs @ np.diag(relative)).max() - 1) / 2
    return float(np.rad2deg(np.arccos(np.clip(cosine, -1, 1))))


def _score(data, tasks, kind):
    rows = []
    for i, task in enumerate(tasks):
        length = int(data["steps"][i])
        w = slice(0, length), i
        error = np.r_[data["initial_error_m"][i], data["error_m"][w]]
        best = int(error.argmin())
        hits = np.flatnonzero(error < 0.02)
        success = bool(hits.size)
        pose = data["initial_pose"][i] if best == 0 else data["box_pose_50hz"][best - 1, i]
        center = np.linalg.norm(pose[:3] - data["goal"][i])
        angle = _angle_deg(pose[3:].reshape(3, 3), data["rotation"][i], kind)
        height = data["height_m"][w]
        impulses = data["armor_impulse_Ns"][w]
        left = impulses[:, 0] + impulses[:, 2]
        right = impulses[:, 1] + impulses[:, 3]
        dual = (left[:, 0] > 2e-5) & (right[:, 0] > 2e-5)
        # A 100 ms break in bilateral contact followed by a new grip.
        regrasp = bool((np.diff(np.flatnonzero(dual)) > 5).any())
        air = height > 0.05
        grasp_lifted = bool((air & dual & (left[:, 1] > 0) & (right[:, 1] > 0)).any())
        ground = impulses[:, GROUPS.index("ground"), 0] > 0
        landed = bool((ground[1:] & np.maximum.accumulate(air)[:-1]).any())
        dropped = bool(data["dropped"][w].any())
        tipped = bool(data["tipped"][w].any())
        chassis = bool(data["chassis_hit_50hz"][w].any())
        wrist = bool((data["wrist_end_N"][w] > 0).any())
        # This secondary metric never affects first-hit scoring. Pure lifts and
        # floor slides cannot count as a clean airborne transport.
        vector = data["goal"][i, :2] - data["start"][i, :2]
        length2 = float(vector @ vector)
        supported = air & dual & (left[:, 1] > 0) & (right[:, 1] > 0)
        net = 0.
        if task == "Air" and supported.any() and length2 > 0:
            xy = data["box_pose_50hz"][w][:, :2]
            net = float((xy[-1] - xy[np.argmax(supported)]) @ vector / length2)
        clean = (success and net >= .5 and not
                 (landed or dropped or tipped or chassis or wrist or regrasp))
        rows.append(dict(
            case=i, task=task, success=success, success_5cm=bool(error[best] < 0.05),
            min_error_m=float(error[best]), first_s=float(hits[0] / 50) if success else None,
            initial_error_m=float(error[0]), final_error_m=float(error[-1]),
            center_m=float(center), angle_deg=angle, best_s=best / 50, seconds=length / 50,
            lifted=bool(air.any()), grasp_lifted=grasp_lifted, landed=landed,
            dropped=dropped, regrasp=regrasp, chassis=chassis, wrist=wrist, tipped=tipped,
            clean_carry=clean, airborne_progress_fraction=net,
        ))
    return rows


@torch.inference_mode()
def evaluate(env, actor, split, replay=None, steps=1000):
    """Use one batch, independent case and sensor seeds, and truncate on first done."""
    if env.auto_reset or not 1 <= steps <= env.max_episode_length:
        raise ValueError("Expected a non-resetting evaluation environment and 1–1000 steps")
    if split not in SEEDS or env.kind != ("cylinder" if split == "cylinder" else "box"):
        raise ValueError("Unexpected split or object kind")
    if split == "wrong" and env.role != "student":
        raise ValueError("The wrong-goal control is for the sensor-only student")
    n, seed = env.num_envs, SEEDS[split]
    distribution = {"wrong": "swap", "cylinder": "test"}.get(split, split)
    cases, tasks = make_cases(n, seed, env.kind, distribution, env.device)
    actor.eval()
    env.rng.manual_seed(seed + 10_000_000)
    env.reset(env.ids, cases)
    original = env.target_world.clone()
    shown = env.ids
    if split == "wrong":
        shown = env.ids.reshape(-1, 3).roll(-1, dims=1).flatten()
        # Only the observed cloud changes. BoxEnv re-encodes both directions at
        # every step. The score template, goal origin and rotation stay intact.
        env.target_world.copy_(original[shown])
    env.rng.manual_seed(seed + 20_000_000)
    obs = env.get_observations()
    p = env.p

    def pose():
        return torch.cat((p.pos[:, p.box], p.rot[:, p.box].flatten(1)), 1)

    initial, _ = env._error(env.ids)
    static = dict(
        initial_error_m=initial, initial_pose=pose(), size=cases[0], start=cases[1],
        yaw=cases[2], goal=cases[3], rotation=cases[4], scoring_points=env.template,
        scoring_goal=env.score_world, target_world=original, shown_target_world=env.target_world,
        shown_case=shown, initial_qpos=p.q.clone(),
    )
    trace = {}
    ended = torch.full_like(env.ids, steps)
    active = torch.ones_like(env.ids, dtype=torch.bool)
    invalid = torch.zeros_like(active)
    for step in range(steps):
        action = actor(obs)
        obs, _, terminal, extra = env.step(action)
        metrics = extra["metrics"]
        invalid |= active & (
            p.history_t.bool() | ~torch.isfinite(p.q).all(1) |
            ~torch.isfinite(metrics["error_m"]) | ~torch.isfinite(action).all(1)
        )
        sample = dict(
            box_pose_50hz=pose(), error_m=metrics["error_m"], height_m=metrics["height_m"],
            armor_impulse_Ns=p.armor.tensor, chassis_hit_50hz=metrics["chassis_hit"].bool(),
            wrist_end_N=metrics["wrist_end_N"], dropped=metrics["dropped"],
            tipped=metrics["tipped"],
        )
        if replay is not None:
            sample.update(qpos=p.q, applied_action_50hz=metrics["applied_action"],
                          armor_area_cm2=metrics["armor_area_cm2"])
            if "replay_extra" in extra:
                if sample.keys() & extra["replay_extra"].keys():
                    raise ValueError("Diagnostic channels cannot overwrite scoring data")
                sample.update(extra["replay_extra"])
        for key, value in sample.items():
            if step == 0:
                trace[key] = value.new_empty((steps, *value.shape))
            trace[key][step].copy_(value)
        ended = torch.where(active & terminal, step + 1, ended)
        active &= ~terminal
        if step % 25 == 24 and not active.any():
            break
    if invalid.any():
        raise RuntimeError("Invalid physics, observation or action during evaluation")
    if steps == env.max_episode_length and active.any():
        raise RuntimeError("Missing terminal events")
    static["steps"] = ended
    data = {key: value.cpu().numpy() for key, value in static.items()}
    length = int(data["steps"].max())
    for key, value in trace.items():
        data[key] = value[:length].cpu().numpy()
    rows = _score(data, tasks, env.kind)
    if replay is not None:
        # Repeat each terminal frame for padding. Only [:steps[i], i] is scored.
        for i, end in enumerate(data["steps"]):
            for key in trace:
                data[key][end:, i] = data[key][end - 1, i]
        success = np.array([row["success"] for row in rows])
        data.update(split=split, seed=seed, kind=env.kind, task=np.asarray(tasks),
                    load_groups=np.asarray(GROUPS), success=success,
                    successes=np.flatnonzero(success), failures=np.flatnonzero(~success),
                    min_error_m=np.asarray([row["min_error_m"] for row in rows]))
        path = Path(replay)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as output:
            np.savez_compressed(output, **data)
    return rows
