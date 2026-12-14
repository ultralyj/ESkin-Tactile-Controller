"""v3.3.0. Ground-start verification. The sealed test split is never used."""
import gc
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch

from harbor.pointgoal.core import read, write_json, sha
from harbor.pointgoal.evaluation import evaluate, SEEDS, _score
from harbor.pointgoal_v3.panel import summarize
from harbor.teacher22.edge_eval import Replay
from harbor.teacher22.edge_control import teacher, freeze, WEIGHTS
from . import learn
from .panel import _audit
from .policy import Model, Control32, AUDIT_NAMES

OLD = 31361213
SECOND = 3312404
HAZARDS = ("wrist", "chassis", "tipped")
VERSION = "3.3.0"


def _seed(checkpoint):
    # Supervision stores its seed on the checkpoint. PPO stores it in run info.
    return int(checkpoint["seed"] if "seed" in checkpoint else checkpoint["info"]["seed"])


class ClosedLoop(Replay):
    def __init__(self, env, actor, path, check):
        self.c = Control32(env, actor)
        self.steps = 0
        self.check = check
        self.net = None
        self.model_seed = None
        if path is not None:
            checkpoint = learn.load(path)
            self.net = Model().to(env.device)
            self.net.load_state_dict(checkpoint["model"], strict=True)
            self.net.eval()
            self.allowed = torch.as_tensor(checkpoint["allowed"], device=env.device, dtype=torch.bool)
            self.threshold = float(checkpoint["threshold"])
            self.model_seed = _seed(checkpoint)
            if self.allowed.shape != (6,) or not self.allowed[0] or not 0 <= self.threshold <= 1:
                raise ValueError("Invalid frozen action mask or threshold")
        self.bad = torch.zeros_like(env.ids, dtype=torch.bool)

    def __call__(self, obs):
        if self.steps % 25 == 0:
            self.check()
        c = self.c
        history = c.features(obs)
        self.bad |= ~torch.isfinite(history).all((1, 2))
        decision = None
        if self.net is not None:
            logits, values = self.net(history)
            self.bad |= ~torch.isfinite(logits).all(1) | ~torch.isfinite(values)
            decision = learn.choose(logits, self.allowed, self.threshold)
        return c.act(obs, decision)

    def step(self, action):
        c = self.c
        choice = c.choice.clone()
        result = super().step(action)
        trace = result[3]["replay_extra"]
        trace.update(prior_load=c.loaded, gate_open=c.gate[:, 0], audit=c.audit,
                     choice=choice, ready=c.ready_mask)
        self.bad |= ~(c.rate_error <= 1e-6) | ~(trace["guard_error"] <= 1e-6)
        if self.steps % 25 == 0 and self.bad.any():
            raise RuntimeError("Invalid evaluation network or protected command")
        return result


def _verify(path, baseline, rows, seed):
    with np.load(path) as data, np.load(baseline) as ref:
        if int(data["seed"]) != seed or len(rows) != 96 or list(data["task"]).count("Air") != 32:
            raise RuntimeError("Incorrect ground evaluation panel")
        for key in ("task", "seed", "size", "initial_qpos", "goal", "rotation",
                    "target_world", "scoring_goal", "scoring_points", "start"):
            np.testing.assert_array_equal(data[key], ref[key], err_msg=key)
        trace = {k: data[k] for k in ("steps", "initial_error_m", "initial_pose", "error_m",
                 "box_pose_50hz", "height_m", "goal", "rotation", "start", "armor_impulse_Ns",
                 "wrist_end_N", "chassis_hit_50hz", "dropped", "tipped")}
        if _score(trace, data["task"], "box") != rows:
            raise RuntimeError("Archived trajectory does not reproduce scores")
        steps = trace["steps"]
        audit = data["audit"]
        counts = _audit(dict(audit=audit), np.zeros(len(rows), int), steps)
        active = np.arange(len(audit))[:, None] < steps
        ready = active & data["ready"]
        return dict(changed_scenes=int((counts[:, 3] > 0).sum()),
                    changed_cases=np.flatnonzero(counts[:, 3] > 0).tolist(),
                    arm_changed_frames=int(counts[:, 4].sum()),
                    hazard_cases={k: [r["case"] for r in rows if r[k]] for k in HAZARDS},
                    changed_frames=int(counts[:, 3].sum()), ready=int(ready.sum()),
                    decisions=np.bincount(data["choice"][ready], minlength=6).tolist(),
                    max_guard_error=float(data["guard_error"][active].max()), frames=int(steps.sum()))


def _contrast(first, other):
    f, y = set(first["clean"]), set(other["clean"])
    changes = {key: other[key]-first[key] for key in ("hit", *HAZARDS)}
    changed = set(other["changed_cases"])
    gained = (y-f) & changed
    net = len(gained)-len(f-y)
    added = {k: sorted(set(other["hazard_cases"][k])-set(first["hazard_cases"][k]))
             for k in HAZARDS}
    return dict(net=net, gained=sorted(gained), lost=sorted(f-y), common=sorted(f & y),
                no_command_gain=sorted((y-f)-changed), new_events=added, changes=changes,
                eligible=bool(net >= 3 and changes["hit"] >= 0 and not (f-y) and not any(added.values())))


def _batch(folder, seed, candidates, check):
    """F, repeat F and paired candidates. Reuse only verified identical development runs."""
    if seed in (225051, SEEDS["test"]):
        raise ValueError("Test seed is reserved")
    folder.mkdir(exist_ok=True, parents=True)
    report = {}
    env = actor = None
    for tag, path in {"F": None, "Frepeat": None, **candidates}.items():
        check()
        replay = folder/f"{tag}.npz"
        record = folder/f"{tag}-audit.json"
        digest = sha(Path(path)) if path is not None else WEIGHTS["303"]
        if record.exists():
            old = read(record)
            if (old["model_hash"] != digest or old["seed"] != seed or old["replay_hash"] != sha(replay)
                    or old["scores_hash"] != sha(replay.with_suffix(".json"))):
                raise RuntimeError("Stale evaluation record")
            report[tag] = old
            continue
        begin = time.monotonic()
        if env is None:
            env, actor = teacher(96, 303, False)
            freeze(actor, 303)
        controller = ClosedLoop(env, actor, path, check)
        with patch.dict(SEEDS, dev=seed):
            rows = evaluate(controller, controller, "dev", replay=replay)
        if controller.bad.any():
            raise RuntimeError("Invalid final transitions in evaluation")
        write_json(replay.with_suffix(".json"), rows)
        audit = _verify(replay, folder/"F.npz", rows, seed)
        if path is None and audit["changed_frames"]:
            raise RuntimeError("F baseline changed")
        item = dict(seed=seed, tag=tag, model_seed=controller.model_seed,
                    model_hash=digest, replay_hash=sha(replay), scores_hash=sha(replay.with_suffix(".json")),
                    **summarize(rows), **audit, seconds=time.monotonic()-begin)
        if tag != "F":
            item["comparison"] = _contrast(report["F"], item)
        write_json(record, item)
        report[tag] = item
        print("Ground review", tag, seed, item["hit"], item["clean"], flush=True)
    write_json(folder/"summary.json", report)
    return report


def screen(root, path, seed, check):
    """Supervised candidate can proceed directly to confirmation if it passes."""
    report = _batch(Path(root)/"P4"/"dev", seed, {"S": Path(path)}, check)
    return report["S"]["comparison"]["eligible"]


def _paired(panels):
    """Stratified bootstrap. Keep F and both training seeds together within each scene."""
    effects, noise = [], []
    for panel in panels:
        ids = np.arange(1, 96, 3)
        def clean(tag):
            cases = panel[tag]["clean"]
            if not set(cases) <= set(ids):
                raise ValueError("Non-Air case in clean list")
            return np.isin(ids, cases).astype(float)
        baseline = clean("F")
        # Positive effects need an actual intervention. Keep all losses and F variation.
        effects.append(np.stack([np.minimum(clean(tag)-baseline,
                                             np.isin(ids, panel[tag]["changed_cases"]).astype(float))
                                 for tag in ("first", "second")]))
        noise.append(clean("Frepeat")-baseline)
    if len(panels) != 3:
        raise ValueError("Expected three held-out panels")
    effects = np.stack(effects)
    per_scene = effects.mean(1)
    rng = np.random.default_rng(3312404)
    draw = rng.integers(0, 32, size=(10000, 3, 32))
    means = per_scene[np.arange(3)[None, :, None], draw].mean((1, 2))
    ci = np.quantile(means, [.025, .975])
    gains = effects.sum((0, 2))
    # Compare paired mean gain against F's absolute net variation within panels.
    fluctuation = int(np.abs(np.sum(noise, axis=1)).sum())
    passed = {name: sum(p[name]["comparison"]["eligible"] for p in panels)
              for name in ("first", "second")}
    direction = bool((gains > 0).all())
    regressions = []
    for i, panel in enumerate(panels, 1):
        for tag in ("first", "second"):
            comparison = panel[tag]["comparison"]
            if comparison["lost"] or any(comparison["new_events"].values()) or comparison["changes"]["hit"] < 0:
                regressions.append([i,tag])
    enough = bool(not regressions and min(passed.values()) >= 2 and direction and gains.mean() > fluctuation)
    status = "confirmed" if enough and ci[0] > 0 else ("inconclusive" if enough else "failed")
    return dict(status=status, passed_panels=passed, regressions=regressions, independent_air=96,
                net_by_training_seed=gains.tolist(), positive_both=direction,
                f_absolute_net_variation=fluctuation, improvement_pp=100*float(per_scene.mean()),
                ci95_pp=(100*ci).tolist(), paired_draws=len(draw), bootstrap_seed=3312404)


def _finish(folder, report, root):
    origin = root/"batch00-end.json"
    report["elapsed_from_launch_s"] = time.time()-read(origin if origin.exists() else root/"spec.json")["start"]
    status = report["status"]
    lines = ["# PointGoal v3.3 教师复验", "", "版本 3.3.0 · 单卡仿真 · 保持独立测试集封存", "",
             "| 场景组 | 策略 | 命中 /96 | 干净搬运 /32 | 腕端 | 底盘 | 倾倒 | 新增 | 丢失 | 共同成功 |",
             "|---|---|---:|---:|---:|---:|---:|---|---|---|"]
    for name, group in report["panels"].items():
        for tag, item in group.items():
            cells = [name, tag] + [str(v) for v in (item["hit"], len(item["clean"]),
                                                  item["wrist"], item["chassis"], item["tipped"])]
            c = item.get("comparison", {})
            cells.extend(", ".join(map(str, c.get(k, []))) or "—" for k in ("gained", "lost", "common"))
            lines.append("| "+" | ".join(cells)+" |")
    if "paired" in report:
        q = report["paired"]
        lo, hi = q["ci95_pp"]
        lines += ["", f"选中 {report['best']}。三批共 96 个独立空中场景，两训练种子相对首遍 F 的净增为 "
                  f"{q['net_by_training_seed']}。F 各批复跑净差绝对值之和为 {q['f_absolute_net_variation']}。",
                  f"场景配对平均改善 {q['improvement_pp']:.2f} 个百分点，分批重采样 95% 区间为 "
                  f"[{lo:.2f}, {hi:.2f}]。同一场景的两个训练种子一起抽样。"]
        clean = sum(len(panel["first"]["clean"]) for name, panel in report["panels"].items()
                    if name.startswith("hold"))
        hours = report["elapsed_from_launch_s"]/3600
        gain = q["net_by_training_seed"][0]
        report.update(held_first_distinct_clean_per_hour=clean/hours,
                      hours_per_net_new_first=hours/gain if gain > 0 else None)
        lines += ["", f"计入自启动以来的总成本，首份权重在留出组每小时获得 {clean/hours:.2f} 条不同场景的干净轨迹。"
                  + (f"每净增一个干净成功约 {hours/gain:.2f} 小时。" if gain > 0 else "未见净增。")]
    verdict = {"confirmed":"通过仿真教师复验。", "inconclusive":"配对区间未排除零，结果待确认。",
               "failed":"留出复验未过线，保留 F。", "development_failed":"开发集无候选过线，保留 F。"}
    lines[3:3] = ["", "**"+verdict[status]+"**", ""]
    lines += ["", "报告只涉及仿真教师。开发与留出场景均从地面起步，第二次 F 只用于估计波动。",
              "新增成功须有实际双臂或底盘动作变化。保留全部丢失，按场景检查新增腕端、底盘接触和倾倒。"]
    write_json(folder/"result.json", report)
    (folder/"RESULTS.md").write_text("\n".join(lines)+"\n", encoding="utf8")
    return "P4_"+status


def confirm(root, result, seed, holds, check):
    """Select once on development, then independently retrain that recipe once."""
    root = Path(root)
    folder = root/"P4"
    if len({seed, OLD, *holds}) != 5 or len(holds) != 3:
        raise ValueError("Non-independent verification seeds")
    paths = {name: Path(path) for name, path in result["models"].items()}
    if not paths or not set(paths) <= {"S", "A", "B", "C"}:
        raise ValueError("Expected supervised or A/B/C checkpoints")
    dev = _batch(folder/"dev", seed, paths, check)
    report = dict(version=VERSION, test="sealed", audit_names=AUDIT_NAMES,
                  panels=dict(dev=dev), status="development_failed")
    passed = [k for k in paths if dev[k]["comparison"]["eligible"]]
    if not passed:
        return _finish(folder, report, root)
    # Stable tie break by name, after clean count and total first hits.
    best = sorted(passed, key=lambda k: (-len(dev[k]["clean"]), -dev[k]["hit"], k))[0]
    report["best"] = best
    write_json(folder/"selection.json", dict(best=best, digest=sha(paths[best]), seed=seed, holds=holds))
    report["panels"]["regression"] = _batch(folder/"regression", OLD, {"first": paths[best]}, check)
    check()
    gc.collect()
    torch.cuda.empty_cache()
    second = Path(learn.retrain(root, check, best, SECOND, 3500))
    comparison = {"first": paths[best], "second": second}
    if _seed(learn.load(second)) != SECOND or dev[best]["model_seed"] == SECOND:
        raise RuntimeError("Second training seed is not independent")
    panels = []
    for i, hold in enumerate(holds, 1):
        tag = f"hold{i}"
        panel = _batch(folder/tag, hold, comparison, check)
        report["panels"][tag] = panel
        panels.append(panel)
    report["paired"] = _paired(panels)
    report["status"] = report["paired"]["status"]
    return _finish(folder, report, root)
