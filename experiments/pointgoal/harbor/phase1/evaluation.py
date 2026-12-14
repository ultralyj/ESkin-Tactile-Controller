"""Phase 1 v1.0 — fixed development scenes, deterministic single attempts, no videos."""

import hashlib
import json
from pathlib import Path
import runpy

import numpy as np
import torch

from tacdex.armor_metrics import GROUPS, contact_links, summarize
from tacdex.carry_cases import unseen_cases
from tacdex.cloud import box_rotation
from . import manifest_sha256


VERSION = "1.0"
EVAL_SEED = 90173
MILESTONES = (0, 250, 500, 1000, 1500)


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def _audit(folder):
    # Both the stand-alone tarball and the source tree include tests/audit_carry.py.
    for root in Path(__file__).resolve().parents:
        path = root / "tests" / "audit_carry.py"
        if path.is_file():
            return runpy.run_path(str(path))["audit"](folder)
    raise FileNotFoundError("tests/audit_carry.py")


def development_cases(env, smoke):
    """128 standard carry cases, +16 in-place lifts and +16 short carries."""
    blocks = [unseen_cases(env, skip=4096 + 96 * j) for j in range(5)]
    size, pos, yaw, goal, rot = [
        torch.cat([case[32:64] for case in column]) for column in zip(*blocks)
    ]
    # Last 32 are diagnostics; preserve start orientation and request 10 cm clearance.
    goal[128:, 2] = size[128:, 2] / 2 + 0.10
    rot[128:] = box_rotation(yaw[128:] * 0, yaw[128:] * 0, yaw[128:])
    goal[128:144, :2] = pos[128:144, :2]
    direction = torch.nn.functional.normalize(goal[144:, :2] - pos[144:, :2], dim=1)
    goal[144:, :2] = pos[144:, :2] + 0.30 * direction
    tasks = ["Carry"] * 128 + ["Lift"] * 16 + ["Short"] * 16
    indices = [0, 1, 2, 3, 4, 5, 128, 144] if smoke else list(range(160))
    return tuple(t[indices] for t in (size, pos, yaw, goal, rot)), [tasks[i] for i in indices]


def first_attempt_events(height, impulses):
    """Detect floor reload after 1 cm and renewed bilateral grip after a 100 ms gap."""
    lifted = np.maximum.accumulate(height > 0.01)
    ground = impulses[:, GROUPS.index("ground"), 0] > 0
    dual = ((impulses[:, 0, 0] + impulses[:, 2, 0] > 2e-5)
            & (impulses[:, 1, 0] + impulses[:, 3, 0] > 2e-5))
    loaded_frames = np.flatnonzero(dual)
    return dict(
        floor_recontact=bool(np.any(ground[1:] & lifted[:-1])),
        regrasp=bool(np.any(np.diff(loaded_frames) > 5)),
    )


def _streak(flags):
    edges = np.flatnonzero(np.diff(np.r_[False, flags, False]))
    return int((edges[1::2] - edges[::2]).max(initial=0))


def _score(trace, tasks):
    """Use each world's *first* terminal frame, even when other worlds keep running."""
    rows = []
    for i, task in enumerate(tasks):
        steps = int(trace["steps"][i])
        window = slice(0, steps), i
        height = trace["height_m"][window]
        air = height > 0.05
        hit = trace["chassis_hit_50hz"][window]
        area = trace["bilateral_area_cm2_50hz"][window]
        load = trace["armor_impulse_Ns"][window]
        tipped = bool(trace["tipped"][window][-1])
        dropped = bool(trace["dropped"][window][-1])
        errors = trace["error_m"][window]
        held = bool(steps >= 25 and air[-25:].all() and (errors[-25:] < 0.02).all()
                    and not tipped)
        xy = trace["box_pose_50hz"][window][:, :2]
        axis = trace["goal"][i, :2] - trace["start"][i, :2]
        axis = axis / max(1e-10, np.linalg.norm(axis))
        first_air = np.flatnonzero(~air).max(initial=-1) + 1
        along = float((xy[-1] - xy[min(first_air, steps - 1)]) @ axis)
        distance = {"Carry": 0.5, "Short": 0.20, "Lift": 0.0}[task]
        passed = held and (task == "Lift" or along >= distance)
        clear = bool(passed and not hit.any())
        armor = summarize(load, trace["armor_area_cm2"][window], air, clear,
                          trace["box_weight_N"][i])
        events = first_attempt_events(height, load)
        completed = armor.pop("armor_carry")
        rows.append(dict(
            case=i, task=task, seconds=steps / 50, tipped=tipped, dropped=dropped,
            airborne=bool(air.any()), air_steps=int(air.sum()), error_m=float(errors[-1]),
            longest_hold_frames=_streak(air & (errors < 0.02)),
            chassis_touched=bool(hit.any()), chassis_contact_steps=int(hit.sum()),
            air_area_cm2=float(area[air].mean()) if air.any() else 0.0,
            grasp_area_cm2=float(area[air & (area > 0)].mean()) if (air & (area > 0)).any() else 0.0,
            carried_to_goal=bool(passed and task == "Carry"),
            clear_carry=clear and task == "Carry", armor_carry=completed and task == "Carry",
            task_success=completed, first_try=completed and not dropped and not any(events.values()),
            **armor, **events,
        ))
    return rows


def _batch_counts(rows):
    standard = [r for r in rows if r["task"] == "Carry"]
    keys = ("armor_carry", "first_try", "airborne", "armor_transport", "dropped",
            "chassis_touched", "endpoint_loaded", "floor_recontact", "regrasp")
    counts = {k: sum(int(row[k]) for row in standard) for k in keys}
    counts["count"] = len(standard)
    counts["dropped_after_airborne"] = sum(r["airborne"] and r["dropped"] for r in standard)
    counts["transport_and_dropped"] = sum(r["armor_transport"] and r["dropped"] for r in standard)
    counts["median_longest_hold_frames"] = float(np.median([r["longest_hold_frames"] for r in standard]))
    for task in ("Lift", "Short"):
        subset = [r for r in rows if r["task"] == task]
        counts[task] = dict(count=len(subset), success=sum(r["task_success"] for r in subset),
                            first_try=sum(r["first_try"] for r in subset))
    return counts


def _contact_reader(p):
    """Read contact geometry as in tacdex.evaluate, independent of the armor forces."""
    import warp as wp

    pairs = wp.to_torch(p.d.contact.geom)
    world = wp.to_torch(p.d.contact.worldid)
    distance = wp.to_torch(p.d.contact.dist)
    count = wp.to_torch(p.d.nacon)
    indices = torch.arange(len(pairs), device=p.device)
    names = contact_links(p.host)
    side = torch.tensor([1 if s.startswith("l_") else 2 if s.startswith("r_") else 0
                         for s in names], device=p.device)

    def read():
        valid = (indices < count[0]) & (pairs == p.geom).any(1) & (distance <= 0.0005)
        robot = torch.where(pairs[:, 0] == p.geom, pairs[:, 1], pairs[:, 0])
        role = side[robot.long().clamp(0, len(names) - 1)]
        rows = world.long().clamp(0, p.n - 1)
        return torch.stack([
            torch.zeros(p.n, device=p.device, dtype=torch.long).scatter_add_(
                0, rows, (valid & (role == k)).long()
            ) > 0 for k in (1, 2)
        ], dim=1)
    return read


@torch.inference_mode()
def _rollout(env, actor, smoke):
    if env.auto_reset or not env.terminate_on_success or env.cfg["hold_steps"] != 25:
        raise ValueError("Phase 1 requires single-attempt evaluation and a 25-frame hold")
    torch.manual_seed(EVAL_SEED)
    env.rng.manual_seed(EVAL_SEED)
    cases, tasks = development_cases(env, smoke)
    p = env.p
    p.armor.tensor.zero_()
    env.reset(env.ids, cases)
    obs = env.get_observations()
    contact = _contact_reader(p)
    limit = 30 if smoke else env.max_episode_length
    ended = torch.full_like(env.ids, limit)
    done = torch.zeros_like(ended, dtype=torch.bool)
    trace = {}
    frames = []
    last = p.q.clone()
    for t in range(limit):
        action = actor(obs)
        obs, _, terminal, extra = env.step(action)
        if p.history_t.any() or not torch.isfinite(p.q).all():
            raise RuntimeError("Phase 1 evaluation physics overflow or nonfinite state")
        metrics = extra["metrics"]
        values = dict(
            box_pose_50hz=torch.cat((p.pos[:, p.box], p.rot[:, p.box].flatten(1)), dim=1),
            arm_contact_50hz=contact(), chassis_hit_50hz=metrics["chassis_hit"].bool(),
            armor_impulse_Ns=p.armor.tensor, armor_area_cm2=metrics["armor_area_cm2"],
            bilateral_area_cm2_50hz=metrics["bilateral_area_cm2"],
            height_m=metrics["height_m"], error_m=metrics["error_m"],
            tipped=env.tipped, dropped=env.dropped, action_50hz=action,
        )
        for key, arr in values.items():
            if t == 0:
                trace[key] = arr.new_empty((limit, *arr.shape))
            trace[key][t].copy_(arr)
        last[~done] = p.q[~done]
        if t % 4 == 0:
            frames.append(last.clone())
        ended[~done & terminal] = t + 1
        done |= terminal
        if done.all():
            break
    if not smoke and not done.all():
        raise RuntimeError("Incomplete development rollout")
    data = {name: value[:t + 1].cpu().numpy() for name, value in trace.items()}
    data.update(load_groups=np.asarray(GROUPS), task=np.asarray(tasks))
    static = dict(
        qpos=torch.stack(frames), steps=ended, seconds=ended.double() / 50,
        size=cases[0], start=cases[1], yaw=cases[2], goal=cases[3], rotation=cases[4],
        scoring_points=env.template, scoring_goal=env.score_world, target_world=env.target_world,
        box_weight_N=p.fields["body_mass"][:, p.box] * abs(p.host.opt.gravity[2]),
    )
    data.update({name: value.cpu().numpy() for name, value in static.items()})
    return data, tasks

def _finish(folder, data, tasks, identity):
    rows = _score(data, tasks)
    path = folder / "replay.npz"
    tmp = folder / "replay.tmp.npz"
    np.savez_compressed(tmp, **data)
    tmp.replace(path)
    report = dict(split="phase1_dev", cases=rows, **identity)
    _json(folder / "evaluation.json", report)
    audit = _audit(folder)
    if audit["count"] != tasks.count("Carry"):
        raise RuntimeError("Audit missed a carry case")
    for result in audit["cases"]:
        row = rows[result["case"]]
        row["armor_transport"] = result["armor_transport"]
        row["armor_progress_m"] = result["armor_progress_m"]
    _json(folder / "audit.json", audit)
    report["counts"] = _batch_counts(rows)
    _json(folder / "evaluation.json", report)
    checksums = {name: _sha(folder / name) for name in ("evaluation.json", "audit.json", "replay.npz")}
    _json(folder / "complete.json", dict(identity=identity, files=checksums))
    return report["counts"]


def _cached(folder, identity):
    marker = folder / "complete.json"
    if marker.is_file():
        info = json.loads(marker.read_text(encoding="utf-8"))
        if info["identity"] == identity and all(
            (folder / name).is_file() and _sha(folder / name) == info["files"][name]
            for name in ("evaluation.json", "audit.json", "replay.npz")
        ):
            return json.loads((folder / "evaluation.json").read_text(encoding="utf-8"))["counts"]
    return None


def evaluate(out: Path, smoke=False):
    """Evaluate pinned checkpoints sequentially in a single environment."""
    from .engine import build_eval

    out = Path(out)
    location = out / "checkpoints"
    steps = sorted(int(p.stem[5:]) for p in location.glob("step_*.pt")) if smoke else MILESTONES
    if not steps:
        raise FileNotFoundError(f"No pinned checkpoints in {location}")
    env, experiment = None, None
    manifest = manifest_sha256()
    scores = {}
    for step in steps:
        checkpoint = location / f"step_{step:04d}.pt"
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        meta = state["phase1"]
        run = {name: meta[name] for name in ("group", "seed", "start_sha256", "manifest_sha256")}
        if run["manifest_sha256"] != manifest:
            raise ValueError("Use the original Phase 1 bundle for evaluation")
        if experiment is None:
            experiment = run
        if run != experiment or int(meta["step"]) != step or bool(meta.get("smoke", False)) != smoke:
            raise ValueError(f"Mismatched evaluation checkpoint {checkpoint}")
        identity = dict(**run, step=step, checkpoint_sha256=_sha(checkpoint), version=VERSION,
                        smoke=smoke, valid_for_comparison=not smoke, evaluation_seed=EVAL_SEED)
        folder = out / "evaluation" / checkpoint.stem
        folder.mkdir(parents=True, exist_ok=True)
        counts = _cached(folder, identity)
        if counts is None:
            if env is None:
                env, alg = build_eval(state, 8 if smoke else 160, EVAL_SEED)
            else:
                alg.load(state["algorithm"], load_cfg=dict(
                    actor=True, critic=True, optimizer=False, iteration=False
                ), strict=True)
            alg.eval_mode()
            data, tasks = _rollout(env, alg.get_policy(), smoke)
            counts = _finish(folder, data, tasks, identity)
        scores[str(step)] = counts
        print("PHASE1_EVALUATED", step, json.dumps(counts), flush=True)
    if not smoke:
        # Keep all milestones for paired comparisons. Pick one candidate for later replay.
        def rank(step):
            row = scores[str(step)]
            return (row["first_try"], row["armor_carry"],
                    -row["chassis_touched"] - row["endpoint_loaded"], -row["dropped"], -step)
        best = max(steps, key=rank)
        path = location / f"step_{best:04d}.pt"
        _json(out / "best.json", dict(**experiment, step=best, counts=scores[str(best)],
                                     checkpoint=path.relative_to(out).as_posix(),
                                     checkpoint_sha256=_sha(path)))
    result = dict(**experiment, version=VERSION, smoke=smoke, valid_for_comparison=not smoke,
                  evaluation_seed=EVAL_SEED, milestones=scores, resume_steps=state["resume_steps"])
    _json(out / "scores.json", result)
    return result
