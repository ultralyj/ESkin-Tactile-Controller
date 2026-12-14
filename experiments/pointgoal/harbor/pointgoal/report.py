"""Summarize only scored PointGoal runs. No GPU or plotting backend is needed."""

import json
import math
from pathlib import Path
from statistics import fmean

import numpy as np

from . import VERSION


SEEDS = (101, 202)
TIERS = ("S", "M", "L")
ROLES = {"teacher": "选用教师", "bc": "模仿学生", "student": "微调学生"}
SPLITS = {"test": "标准箱", "size": "尺寸外推", "cylinder": "圆桶", "swap": "正确目标", "wrong": "置换目标"}
SIZES = {"test": 96, "size": 48, "cylinder": 48, "swap": 24, "wrong": 24}
TASKS = ("Lift", "Air", "Ground")
TIMES = ("teacher_s", "collect_s", "bc_s", "student_s")


def _read_runs(root):
    runs = {}
    for seed in SEEDS:
        for tier in TIERS:
            path = root / str(seed) / tier / "scores.json"
            if not path.exists():
                continue
            run = json.loads(path.read_text(encoding="utf8"))
            if (int(run["seed"]), run["tier"]) != (seed, tier):
                raise ValueError(f"Mismatched experiment: {path}")
            for role in (*ROLES, "teacher_raw"):
                for split in (("test",) if role.startswith("teacher") else SPLITS):
                    rows = run[role][split]
                    if len(rows) != SIZES[split] or any(
                        sum(r["task"] == task for r in rows) != len(rows) // 3 for task in TASKS
                    ):
                        raise ValueError(f"Incomplete evaluation: {path} {role} {split}")
                    for r in rows:
                        if not math.isfinite(r["min_error_m"]) or r["success"] != (r["min_error_m"] < .02):
                            raise ValueError(f"Inconsistent first-hit score: {path} {role} {split}")
            runs[seed, tier] = run
    return runs


def _cost(run):
    return sum(run[k] for k in TIMES) / 60


def _pct(xs):
    return f"{100 * fmean(xs):.1f}%"


def _rate(rows):
    return _pct(r["success"] for r in rows)


def _errors(rows):
    return 100 * fmean(r["min_error_m"] for r in rows)


def _paired(a, b, triplets=False):
    """Paired percentile bootstrap of b minus a. Keep goals sharing a start together."""
    if [r["task"] for r in a] != [r["task"] for r in b] or not a:
        raise ValueError("Mismatched paired evaluation tasks")
    delta = np.array([[int(y["success"]) - int(x["success"]), x["min_error_m"] - y["min_error_m"]]
                      for x, y in zip(a, b)]) * 100
    rng = np.random.default_rng(712)
    if triplets:
        units = delta.reshape(-1, 3, 2).mean(1)
        boot = units[rng.integers(len(units), size=(4000, len(units)))].mean(1)
    else:
        groups = []
        for task in TASKS:
            units = delta[[r["task"] == task for r in a]]
            groups.append(units[rng.integers(len(units), size=(4000, len(units)))].mean(1))
        boot = np.mean(groups, axis=0)
    lo, hi = np.quantile(boot, [.025, .975], axis=0)
    return [f"{m:+.2f} [{l:+.2f}, {h:+.2f}]" for m, l, h in zip(delta.mean(0), lo, hi)]


def _chart(runs):
    """One row per training seed, two axes per row. All panels share the cost scale."""
    colors = ("#00716F", "#A44C10", "#4844AA")
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1140" height="740" viewBox="0 0 1140 740">',
        '<rect width="1140" height="740" fill="#FBFCFD"/>',
        '<g font-family="Microsoft YaHei, sans-serif" fill="#20334A" font-size="14">',
        '<text x="38" y="39" font-size="22" font-weight="bold">标准箱体 · 独立重跑成本与目标跟踪</text>',
    ]
    for i, name in enumerate(ROLES.values()):
        x = 697 + i * 140
        parts.append(f'<circle cx="{x}" cy="32" r="5" fill="{colors[i]}"/>'
                     f'<text x="{x+13}" y="37">{name}</text>')
    xmax = max(1, math.ceil(max(_cost(r) for r in runs.values())))
    peaks = [100 * fmean(r["success"] for r in run[role]["test"]) for run in runs.values() for role in ROLES]
    errors = [_errors(run[role]["test"]) for run in runs.values() for role in ROLES]
    ymax = [max(4, math.ceil(max(peaks) / 4) * 4), max(4, math.ceil(max(errors) / 4) * 4)]
    for j, seed in enumerate(SEEDS):
        top = 108 + 310 * j
        for col, label in enumerate(("首次达标率（%）", "平均最小点云误差（cm）")):
            x0, w, h = 85 + col * 550, 442, 191
            parts.append(f'<text x="{x0}" y="{top-17}" font-weight="bold">种子 {seed} · {label}</text>')
            for tick in range(5):
                y = top + h * (1 - tick / 4)
                x = x0 + w * tick / 4
                parts.append(f'<path d="M{x0} {y}h{w}" stroke="#DDE4EB"/>'
                             f'<text x="{x0-10}" y="{y+5}" text-anchor="end">{ymax[col]*tick/4:g}</text>'
                             f'<text x="{x}" y="{top+h+24}" text-anchor="middle">{xmax*tick/4:g}</text>')
            parts.append(f'<text x="{x0+w/2}" y="{top+h+52}" text-anchor="middle">完整训练成本（分钟）</text>')
            for i, role in enumerate(ROLES):
                points = []
                for tier in TIERS:
                    run = runs.get((seed, tier))
                    if not run:
                        continue
                    rows = run[role]["test"]
                    value = _errors(rows) if col else 100 * fmean(r["success"] for r in rows)
                    x, y = x0 + w * _cost(run) / xmax, top + h * (1 - value / ymax[col])
                    points.append(f"{x:.2f},{y:.2f}")
                    parts.append(f'<circle cx="{x}" cy="{y}" r="{6-i*1.6}" fill="{colors[i]}">'
                                 f'<title>{tier} {ROLES[role]} {value:.2f}</title></circle>')
                if len(points) > 1:
                    pts = " ".join(points)
                    parts.append(f'<polyline points="{pts}" stroke="{colors[i]}" stroke-width="2" fill="none"/>')
    parts.append("</g></svg>")
    return "\n".join(parts)


def _table(lines, columns):
    lines += ["", "| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]


def _row(lines, *values):
    lines.append("| " + " | ".join(map(str, values)) + " |")


def _violations(rows):
    return sum(r["chassis"] or r["wrist"] or r["tipped"] for r in rows)


def _decision(runs):
    if len(runs) != 6:
        return "尚未集齐两种子三档结果，暂不判断扩量收益。"
    gains, risk, err = [], [], []
    for seed in SEEDS:
        m, l = (runs[seed, t]["student"]["test"] for t in ("M", "L"))
        gains.append(100 * (sum(r["success"] for r in l) - sum(r["success"] for r in m)) / len(m))
        risk.append(_violations(l) - _violations(m))
        err.append(_errors(m) - _errors(l))
    result = (f"微调学生从 M 到 L 的标准箱首次达标率，种子 101 变化 {gains[0]:+.2f} 个百分点，"
              f"种子 202 变化 {gains[1]:+.2f} 个百分点，平均变化 {fmean(gains):+.2f} 个百分点。"
              f"出现底盘接触、腕端受力或侧翻的回合数分别变化 {risk[0]:+d}、{risk[1]:+d}。")
    if min(gains) > 0 and fmean(gains) >= 5 and max(risk) <= 0:
        return result + "达到预设扩量条件，建议增加独立训练种子复测。"
    if fmean(err) > 0:
        return result + f"平均最小误差降低 {fmean(err):.2f} cm。暂缓扩量，先核查示范覆盖与学生闭环误差。"
    return result + "未达到扩量条件，建议暂缓加训。"


def report(root: Path):
    root = Path(root)
    runs = _read_runs(root)
    lines = ["# 点云目标控制器训练报告", "", f"版本 {VERSION} · 已计分 {len(runs)}/6 档 · 理想仿真表面点云",
             "", _decision(runs), "",
             "同一回合内双向表面最近邻均距首次小于 2 cm 即达标。三类任务样本等量。"
             "抬升、掉落和违规单列。结果只适用于本次仿真和点云条件。"]
    if not runs:
        (root / "report.md").write_text("\n".join(lines) + "\n", encoding="utf8")
        return
    lines += ["", "![标准箱训练曲线](curves.svg)", "",
              "横轴是每档从共同起点独立重跑的完整成本，三条线共用同档的横坐标。"
              "各阶段同时扩量，只能判断整个流程的收益。图内重合点可查下表。",
              "", "## 标准箱盲测", "",
              "每行 96 例，每类 32 例。首次时间仅统计达标回合，中心与姿态误差取点云距离最小的一帧。"
              "原始教师取当档最后权重，选用教师按开发集选优。"]
    _table(lines, ["种子/档", "策略", "达标数", "2 cm", "5 cm", "抬升", "空运", "地移",
                   "最小均距 cm", "中心 cm", "转角 °", "首次 s"])
    for (seed, tier), run in runs.items():
        for role, name in {"teacher_raw": "原始教师", **ROLES}.items():
            rows = run[role]["test"]
            first = [r["first_s"] for r in rows if r["first_s"] is not None and r["success"]]
            _row(lines, f"{seed}/{tier}", name, sum(r["success"] for r in rows), _rate(rows),
                 _pct(r["min_error_m"] < .05 for r in rows),
                 *(_rate([r for r in rows if r["task"] == t]) for t in TASKS),
                 f"{_errors(rows):.2f}", f"{100*fmean(r['center_m'] for r in rows):.2f}",
                 f"{fmean(r['angle_deg'] for r in rows):.2f}", f"{fmean(first):.2f}" if first else "—")
    lines += ["", "## 标准箱动作与接触", "", "各列按发生过该事件的回合数统计，同一回合可计入多列。"]
    lines += ["掉落信号取 50 Hz 采样，可能漏掉触地时已减速的情况。再次接地包含主动放下。"
              "空中搬运仅统计 32 个空中移动目标，要求首次双臂承重离地后沿目标净移动至少一半水平距离、"
              "成功到达且未再次接地、触发掉落、重抓、违规或侧翻。"]
    _table(lines, ["种子/档", "策略", "离地", "双臂承重举起", "掉落信号", "再次接地", "重抓", "底盘", "腕端", "侧翻", "空中搬运"])
    for (seed, tier), run in runs.items():
        for role, name in ROLES.items():
            _row(lines, f"{seed}/{tier}", name, *(sum(r[k] for r in run[role]["test"]) for k in
                 ("lifted", "grasp_lifted", "dropped", "landed", "regrasp", "chassis", "wrist", "tipped", "clean_carry")))
    lines += ["", "## 未见尺寸、圆桶和目标置换", "",
              "每格为 2 cm 达标率与平均最小误差（cm）。尺寸、圆桶各 48 例。"
              "目标对照在 8 个相同起点分别给三种目标，共 24 例。"]
    _table(lines, ["种子/档", "策略", *list(SPLITS.values())[1:]])
    for (seed, tier), run in runs.items():
        for role in ("bc", "student"):
            _row(lines, f"{seed}/{tier}", ROLES[role],
                 *(f"{_rate(run[role][s])} / {_errors(run[role][s]):.2f}" for s in list(SPLITS)[1:]))
    lines += ["", "## 配对差异", "",
              "正值表示后者更好。按相同场景配对，各任务内有放回抽样 4,000 次，列出 95% 百分位区间。"
              "目标置换以同起点的三场为一组重采样。区间只反映当前种子下的场景差异，"
              "两个种子不足以可靠估计训练方差。没有观测到差异时，零宽度区间不能证明两者等效。"]
    _table(lines, ["种子", "策略", "对照", "达标率变化（百分点）", "最小误差降低 cm"])
    for seed in SEEDS:
        for role, name in ROLES.items():
            for low, high in (("S", "M"), ("M", "L"), ("S", "L")):
                if (seed, low) in runs and (seed, high) in runs:
                    a, b = (runs[seed, tier][role]["test"] for tier in (low, high))
                    _row(lines, seed, name, f"标准箱 {low} → {high}", *_paired(a, b))
        for tier in TIERS:
            if (seed, tier) not in runs:
                continue
            run = runs[seed, tier]
            _row(lines, seed, tier, "标准箱 模仿 → 微调",
                 *_paired(run["bc"]["test"], run["student"]["test"]))
            _row(lines, seed, tier, "微调学生 置换 → 正确",
                 *_paired(run["student"]["wrong"], run["student"]["swap"], True))
    lines += ["", "## 单位训练时间的增益", "",
              "以完整重跑用时和微调学生在标准箱的表现计算。时间差不为正时不做除法。"]
    _table(lines, ["种子", "比较", "新增卡时", "百分点/卡时", "最小误差降低 cm/卡时"])
    for seed in SEEDS:
        for low, high in (("S", "M"), ("M", "L"), ("S", "L")):
            if (seed, low) not in runs or (seed, high) not in runs:
                continue
            a, b = [runs[seed, t] for t in (low, high)]
            dh = (_cost(b) - _cost(a)) / 60
            before, after = a["student"]["test"], b["student"]["test"]
            dp = 100 * (fmean(r["success"] for r in after) - fmean(r["success"] for r in before))
            de = _errors(before) - _errors(after)
            _row(lines, seed, f"{low} → {high}", f"{dh:.3f}",
                 f"{dp/dh:+.2f}" if dh > 0 else "—", f"{de/dh:+.2f}" if dh > 0 else "—")
    lines += ["", "## 示范与算力", "",
              "有效轨迹包括成功轨迹及有进展的补充前缀。逐档教师耗时包含共享前缀。"
              "各阶段均以分钟计，括号内是该档占比。L40 仅将两段 PPO 总步数按历史 6,953 步/秒折算，"
              "不含采集、模仿与评测，未实测新网络的 L40 吞吐。"]
    _table(lines, ["来源", "选用教师新增轮", "尝试", "成功", "补充", "有效", "样本", "教师", "采集",
                   "模仿", "学生", "独立总计", "PPO 步数", "L40 卡时"])
    for (seed, tier), run in runs.items():
        stats, total = run["demos"], _cost(run)
        steps = run["teacher_env_steps"] + run["student_env_steps"]
        _row(lines, f"[{seed}/{tier}]({seed}/{tier}/scores.json)", run["teacher_step"],
             *(stats[k] for k in ("attempts", "successes", "fallbacks", "valid", "samples")),
             *(f"{run[k]/60:.2f} ({run[k]/60/max(total, 1e-12):.1%})" for k in TIMES),
             f"{total:.2f}", f"{steps:,}", f"{steps/6953/3600:.3f}")
    independent = sum(_cost(r) for r in runs.values())
    shared = sum(sum(r[k] for k in TIMES[1:]) for r in runs.values())
    shared += sum(next((runs[s, t]["teacher_s"] for t in reversed(TIERS) if (s, t) in runs), 0)
                  for s in SEEDS)
    lines += ["", f"已计分档位独立重跑合计 {independent:.2f} 分钟。每种子只计最高已完成档的教师耗时，"
              f"去重后四阶段用时 {shared/60:.2f} 分钟，另需预检、评测和文件读写时间。"]
    if (root / "budget.json").exists():
        lines += ["", "[预算与吞吐校准](budget.json)"]
    (root / "curves.svg").write_text(_chart(runs), encoding="utf8")
    (root / "report.md").write_text("\n".join(lines) + "\n", encoding="utf8")


if __name__ == "__main__":
    import sys
    report(Path(sys.argv[1]))
