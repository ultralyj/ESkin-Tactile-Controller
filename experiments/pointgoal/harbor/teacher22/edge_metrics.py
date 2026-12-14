"""PointGoal v2.2.5 replay audit, paired comparisons and preregistered decisions.

Run with python -m harbor.teacher22.edge_metrics ROOT. One split per directory.
All edge and slip channels are aligned to the completed 20 ms control interval.
"""
import csv
import json
from pathlib import Path
import re
import sys

import numpy as np

from harbor.pointgoal.evaluation import _score
from tacdex.armor_metrics import GROUPS
from .verify_authority import PAIRED, TASKS


HZ = 50
SEEDS = (303, 404)
TAG = re.compile(r"(303|404)-(F|repeat|[RE](?:48|96|192))")
WINDOWS = ((0, 150), (150, 400), (400, 1001))
TRACES = ("steps", "error_m", "box_pose_50hz", "height_m", "armor_impulse_Ns",
          "wrist_end_N", "chassis_hit_50hz", "dropped", "tipped", "edge", "edge_loads", "slip_m_s")


def first(mask, count=1):
    """Start of the first complete run. Short terminal fragments do not count."""
    if len(mask) < count:
        return None
    idx = np.flatnonzero(mask) if count == 1 else np.flatnonzero(
        np.convolve(mask, np.ones(count, dtype=int), "valid") == count)
    return int(idx[0]) if idx.size else None


def ratio(a, b):
    return float(a / b) if b else None


def median(values):
    present = [x for x in values if x is not None]
    return float(np.median(present)) if present else None


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        if rows:
            fields = list(dict.fromkeys(k for row in rows for k in row))
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def read_replay(path, reference):
    with np.load(path) as replay:
        split = str(replay["split"])
        n, seed = {"dev": (96, 221217), "test": (192, 225051)}[split]
        if int(replay["seed"]) != seed or str(replay["kind"]) != "box":
            raise ValueError(f"Unexpected split metadata in {path.name}")
        static = {k: replay[k] for k in PAIRED}
        if reference:
            for key in PAIRED:
                np.testing.assert_array_equal(reference[key], static[key], err_msg=f"{path.name}/{key}")
        else:
            reference.update(static)
        np.testing.assert_array_equal(static["load_groups"], GROUPS)
        np.testing.assert_array_equal(static["task"], np.tile(TASKS, n // 3))
        np.testing.assert_array_equal(static["shown_case"], np.arange(n))
        np.testing.assert_array_equal(static["shown_target_world"], static["target_world"])
        d = {**static, **{k: replay[k] for k in TRACES}}
        steps, error = d["steps"], d["error_m"]
        if error.shape != (steps.max(), n) or steps.min() < 1 or steps.max() > 1000:
            raise ValueError(f"Unexpected lengths in {path.name}")
        valid = np.arange(len(error))[:, None] < steps
        for k in TRACES[1:]:
            if not np.isfinite(d[k][valid]).all():
                raise ValueError(f"Invalid {k} in {path.name}")
        if d["edge"].shape != (*valid.shape, 8) or d["edge_loads"].shape != (*valid.shape, 4):
            raise ValueError(f"Unexpected edge channels in {path.name}")
        mask = d["edge"][valid, 4:]
        if not np.isin(mask, [0, 1]).all() or (mask[:, 2:] > mask[:, :2]).any():
            raise ValueError(f"Invalid edge mask in {path.name}")
        # Score independently of the evaluation JSON and padded terminal frames.
        scores = _score(d, static["task"], "box")
        np.testing.assert_array_equal(replay["success"], [r["success"] for r in scores])
        np.testing.assert_array_equal(replay["min_error_m"], [r["min_error_m"] for r in scores])
        for i, row in enumerate(scores):
            tip = first(d["tipped"][:steps[i], i])
            end = max(1, round(HZ * row["first_s"])) if row["success"] else 1000
            if steps[i] != min(end, tip + 1 if tip is not None else 1000):
                raise ValueError(f"Unexpected first terminal in {path.name}, case {i}")
    return split, d, scores


def draw(path, title, signals):
    """Plot raw left and right signals. Invalid samples appear as breaks."""
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="750" height="530" '
           'viewBox="0 0 750 530" font-family="sans-serif" font-size="13" fill="#23364a">',
           '<rect width="100%" height="100%" fill="white"/>',
           f'<text x="22" y="23">{title}</text>',
           '<text x="605" y="23" fill="#00757c">Left</text>',
           '<text x="665" y="23" fill="#bc5213">Right</text>']
    for i, (label, series) in enumerate(signals.items()):
        y = 53 + 116 * i
        finite = series[np.isfinite(series)]
        low = min(float(finite.min()), 0.) if len(finite) else 0.
        high = max(float(finite.max()), 0.) if len(finite) else 1.
        if high == low:
            high += 1.
        svg.append(f'<text x="22" y="{y}">{label}</text>')
        for j in range(3):
            level, yy = high - (high-low)*j/2, y+12+40*j
            svg.append(f'<path d="M90 {yy} H720" stroke="#dde6ec"/>')
            svg.append(f'<text x="80" y="{yy+5}" text-anchor="end">{level:.3g}</text>')
        for curve, color in zip(series.T, ("#00757c", "#bc5213")):
            line = []
            for sample, value in enumerate(curve):
                if np.isfinite(value):
                    xx = 720 - 630*(len(curve)-sample)/HZ
                    yy = y+12+80*(high-value)/(high-low)
                    line.append(f'{"L" if sample and np.isfinite(curve[sample-1]) else "M"}{xx:.1f} {yy:.2f}')
                    if (not sample or not np.isfinite(curve[sample-1])) and (
                            sample+1 == len(curve) or not np.isfinite(curve[sample+1])):
                        svg.append(f'<circle cx="{xx:.1f}" cy="{yy:.2f}" r="2" fill="{color}"/>')
            svg.append(f'<path d="{" ".join(line)}" fill="none" stroke="{color}" stroke-width="2"/>')
    for tick in range(5):
        svg.append(f'<text x="{90+157.5*tick}" y="519" text-anchor="middle">{tick/4-1:g} s</text>')
    path.write_text("\n".join(svg + ["</svg>"]), encoding="utf8")


def segment(tag, i, support, dual, ground, dropped, edge, loads, arms, slip, success, plot_dir):
    """Past first support only. Times are relative offsets in samples."""
    loss = first(~dual, 5)
    drop = None if dropped[0] else first(dropped)
    land = first(ground)
    events = dict(loss=loss, land=land, drop=drop)
    depth = np.where(edge[:, 4:6].astype(bool), edge[:, :2] * 100, np.nan)
    rate = np.where(edge[:, 6:8].astype(bool), edge[:, 2:4] * 100, np.nan)
    valid_step = np.isfinite(slip).all(1)
    valid_rate = np.isfinite(rate).all(1)
    duration = len(support)
    detail = []
    for a, b in WINDOWS:
        live = a < duration
        use = (np.arange(duration) >= a) & (np.arange(duration) < b)
        entry = dict(tag=tag, case=i, start_s=a/HZ, observed=int(live),
                     earlier_success=int(success and not live), frames=int(use.sum()))
        for event, t in events.items():
            entry[f"risk_{event}"] = int(live and (t is None or t >= a))
            entry[event] = int(t is not None and a <= t < b)
        moving = use & valid_step
        migrating = use & valid_rate
        entry.update(
            slip_frames=int(moving.sum()), rate_frames=int(migrating.sum()),
            down_cm=float(np.maximum(0., -slip[moving].mean(1)).sum()/HZ) if moving.any() else None,
            toward_edge_cm=float(rate[migrating].mean(1).sum()/HZ) if migrating.any() else None,
        )
        detail.append(entry)
    # Compare pre-loss and sustained-support segments. Truncated pre-loss
    # records are retained with their frame counts and excluded from medians.
    pre = []
    if loss is not None:
        pre.append(("pre_loss", loss))
    start = first(support[:loss], HZ)
    if start is not None:
        pre.append(("supported", start+HZ))
    spans = []
    for kind, end in pre:
        w = slice(max(0, end-HZ), end)
        signals = {"Top margin (cm)": depth[w], "Relative vertical speed (cm/s)": slip[w],
                   "Normal force (N)": arms[w, :, 0] * HZ, "Upward force (N)": arms[w, :, 1] * HZ}
        row = dict(tag=tag, case=i, kind=kind, frames=len(depth[w]), end_s=end/HZ, drop=int(drop is not None))
        for label, values in zip(("margin_cm", "relative_cm_s", "normal_N", "upward_N"), signals.values()):
            for arm, curve in zip(("L", "R"), values.T):
                ok = np.isfinite(curve)
                row[f"{arm}_{label}"] = float(curve[ok].mean()) if ok.any() else None
                row[f"{arm}_{label}_n"] = int(ok.sum())
        spans.append(row)
        if plot_dir is not None:
            label = "before first loss" if kind == "pre_loss" else "continuous support"
            title = f"{tag}    Air {i}    {label}    window end +{end/HZ:.2f} s"
            draw(plot_dir/f"{tag}-{i}-{kind}.svg", title, signals)
    fields = {f"{k}_s": t/HZ if t is not None else None for k, t in events.items()}
    fields.update(edge_forearm_Ns=float(loads[support, :2].sum()), edge_upper_Ns=float(loads[support, 2:].sum()))
    return fields, detail, spans


def analyze(tag, d, scores, plot_dir=None):
    cases, windows, spans = [], [], []
    for i, score in enumerate(scores):
        w = slice(0, int(d["steps"][i])), i
        loads = d["armor_impulse_Ns"][w]
        arms = loads[:, :2] + loads[:, 2:4]
        dual = (arms[..., 0] > 2e-5).all(1)
        support = dual & (arms[..., 1] > 0).all(1) & (d["height_m"][w] > .05)
        lift = first(support)
        drop = first(d["dropped"][w])
        valid = d["edge"][w][:, 4:6].astype(bool).all(1)
        row = dict(tag=tag, case=i, task=score["task"], hit=int(score["success"]),
                   near=int(score["success_5cm"]), clean=int(score["clean_carry"]),
                   best_cm=score["min_error_m"]*100, progress=score["airborne_progress_fraction"],
                   grasp=int(lift is not None), drop=int(lift is not None and drop is not None and drop > lift),
                   any_drop=int(drop is not None), lift_step=lift+1 if lift is not None else None,
                   supported=int(support.sum()), edge_valid=int((valid & support).sum()))
        for key in ("landed", "regrasp", "tipped", "wrist", "chassis"):
            row[key] = int(score[key])
        if score["task"] == "Air" and lift is not None:
            # The original proxy exists only while that forearm carries load.
            speed = np.where(loads[:, :2, 0] > 2e-5, d["slip_m_s"][w]*100, np.nan)
            fields, bins, comparisons = segment(
                tag, i, support[lift:], dual[lift:], loads[lift:, GROUPS.index("ground"), 0] > 0,
                d["dropped"][w][lift:], d["edge"][w][lift:], d["edge_loads"][w][lift:],
                arms[lift:], speed[lift:], score["success"], plot_dir)
            row.update(fields)
            windows.extend(bins)
            spans.extend(comparisons)
        cases.append(row)
    return cases, windows, spans


def totals(rows):
    counts = {k: sum(row[k] for row in rows) for k in (
        "hit", "near", "clean", "grasp", "drop", "any_drop", "landed", "regrasp", "wrist", "chassis",
        "tipped", "supported", "edge_valid")}
    counts.update(n=len(rows), drop_given_grasp=ratio(counts["drop"], counts["grasp"]),
                  mean_best_cm=ratio(sum(r["best_cm"] for r in rows), len(rows)))
    return counts


def summarize(rows, windows, spans):
    report = {task: totals([r for r in rows if task == "all" or r["task"] == task])
              for task in ("all", *TASKS)}
    air = report["Air"]
    report["edge_coverage"] = ratio(air["edge_valid"], air["supported"])
    report["windows"] = {}
    for a, _ in WINDOWS:
        part = [row for row in windows if row["start_s"] == a/HZ]
        entry = {k: sum(r[k] for r in part) for k in (
            "observed", "earlier_success", "risk_loss", "loss", "risk_drop", "drop", "risk_land", "land",
            "slip_frames", "rate_frames")}
        for name in ("down_cm", "toward_edge_cm"):
            entry["median_"+name] = median(r[name] for r in part)
        report["windows"][str(a//HZ)] = entry
    features = ("L_margin_cm", "R_margin_cm", "L_relative_cm_s", "R_relative_cm_s",
                "L_normal_N", "R_normal_N", "L_upward_N", "R_upward_N")
    full = {(r["case"], r["kind"]): r for r in spans if r["frames"] == HZ}
    for kind in ("pre_loss", "supported"):
        part = [r for r in full.values() if r["kind"] == kind]
        report[kind] = dict(n=len(part), **{k: median(r[k] for r in part) for k in features})
    # Paired, disjoint one-second windows within the same dropped Air case.
    paired = []
    for (i, kind), later in full.items():
        earlier = full.get((i, "supported"))
        if kind == "pre_loss" and later["drop"] and earlier and earlier["end_s"] + 1 <= later["end_s"]:
            paired.append((earlier, later))
    report["drop_pre_loss_minus_supported"] = dict(n=len(paired), **{
        k: median(y[k]-x[k] for x, y in paired if x[k] is not None and y[k] is not None)
        for k in features})
    return report


def compare(rows, old, new):
    """Paired on seed and case. An ungrasped case cannot count as a rescue."""
    for seed in SEEDS:
        a, b = f"{seed}-{old}", f"{seed}-{new}"
        if a not in rows or b not in rows:
            continue
        for x, y in zip(rows[a], rows[b], strict=True):
            if (x["case"], x["task"]) != (y["case"], y["task"]):
                raise ValueError("Cases are not aligned")
            common = bool(x["grasp"] and y["grasp"] and x["task"] == "Air")
            delta = dict(seed=seed, case=x["case"], task=x["task"], old=old, new=new,
                         common_air=int(common), saved=int(common and x["drop"] > y["drop"]),
                         lost=int(common and x["drop"] < y["drop"]))
            for k in ("grasp", "drop", "hit", "clean", "landed", "wrist", "chassis", "tipped", "best_cm"):
                delta["before_"+k] = x[k]
                delta["after_"+k] = y[k]
                delta[k] = y[k] - x[k]
            yield delta


def candidate(pairs, mode):
    air = [p for p in pairs if p["task"] == "Air"]
    prev = {p["case"] for p in air if p["before_clean"]}
    curr = {p["case"] for p in air if p["after_clean"]}
    clean_change = [sum(p["clean"] for p in air if p["seed"] == seed) for seed in SEEDS]
    net = sum(p["saved"] - p["lost"] for p in air)
    base_ok = sum(p["grasp"] for p in air) >= 0 and sum(p["hit"] for p in pairs) >= 0
    safety_ok = all(sum(p[key] for p in pairs) <= 0 for key in ("wrist", "chassis", "tipped"))
    return dict(
        mode=mode, n=len(pairs), clean=sum(p["after_clean"] for p in air),
        clean_change=clean_change, gained_cases=sorted(curr-prev), lost_cases=sorted(prev-curr),
        common_air=sum(p["common_air"] for p in air), net_saved=net,
        saved=[[p["seed"], p["case"]] for p in air if p["saved"]],
        lost=[[p["seed"], p["case"]] for p in air if p["lost"]],
        base_ok=base_ok, safety_ok=safety_ok,
        extend=base_ok and (len(curr) > len(prev) or net >= 2),
        promote=base_ok and safety_ok and len(curr-prev) >= 2 and min(clean_change) >= 0 and net > 0,
    )


def decision(groups, pairs):
    """No early selection on 48 alone or an incomplete pair of seeds."""
    stage = 192 if any(key.endswith("192") for key in groups) else 96
    levels = (48, 96, 192) if stage == 192 else (48, 96)
    required = ["F", "repeat", *(f"{m}{k}" for m in "RE" for k in levels)]
    missing = [f"{s}-{m}" for m in required for s in SEEDS if f"{s}-{m}" not in groups]
    results = {}
    for mode in required[2:]:
        batch = [p for p in pairs if p["old"] == "F" and p["new"] == mode]
        if {p["seed"] for p in batch} == set(SEEDS):
            results[mode] = candidate(batch, mode)
    report = dict(action="wait", selected=None, missing=missing, candidates=results)
    if missing:
        return report
    ready = [r for r in results.values() if r["promote"]]
    if ready:
        winner = max(ready, key=lambda r: (r["clean"], r["net_saved"],
                                            -int(r["mode"][1:]), r["mode"][0] == "R"))
        report.update(action="test", selected=winner["mode"])
    elif stage == 96 and any(r["extend"] for r in results.values()):
        report["action"] = "extend"
    else:
        report["action"] = "stop"
    return report


def intervals(pairs):
    """Group repeated weights by case, then resample cases within each task."""
    rng = np.random.default_rng(225051)
    result = {}
    for task in TASKS:
        by_seed = [[r for r in pairs if r["seed"] == seed and r["task"] == task] for seed in SEEDS]
        if any(len(batch) != 64 for batch in by_seed):
            raise ValueError("Both paired test batches are required")
        keys = ("clean", "hit", "grasp", "drop", "best_cm")
        values = np.array([[[r[k] for k in keys] for r in batch] for batch in by_seed]).mean(0)
        samples = values[rng.integers(0, 64, (10000, 64))].mean(1)
        result[task] = {k: dict(mean=float(values[:, j].mean()),
                                interval95=np.percentile(samples[:, j], [2.5, 97.5]).tolist())
                        for j, k in enumerate(keys)}
    return result


def main(root):
    root = Path(root)
    files = sorted(p for p in root.glob("*.npz") if TAG.fullmatch(p.stem))
    if not files:
        raise FileNotFoundError(f"No v2.2.5 replays in {root}")
    reference, groups, runs = {}, {}, {}
    windows, spans = [], []
    for path in files:
        tag = path.stem
        split, data, scores = read_replay(path, reference)
        plots = None
        if tag.endswith("-F"):
            plots = root/"edge_plots"
            plots.mkdir(exist_ok=True)
        cases, bins, segments = analyze(tag, data, scores, plots)
        del data
        groups[tag] = cases
        runs[tag] = summarize(cases, bins, segments)
        windows.extend(bins)
        spans.extend(segments)
    modes = sorted({tag.split("-")[1] for tag in groups})
    contrasts = [("F", mode) for mode in modes if mode != "F"]
    contrasts += [("R"+mode[1:], mode) for mode in modes if mode.startswith("E")]
    pairs, test = [], {}
    for old, new in contrasts:
        batch = list(compare(groups, old, new))
        pairs.extend(batch)
        if split == "test" and len(batch) == 384:
            test[f"{new}-{old}"] = intervals(batch)
    coverage = [r["edge_coverage"] for tag, r in runs.items() if tag.endswith(("-F", "-repeat"))]
    coverage_ok = bool(coverage) and all(x is not None and x >= .80 for x in coverage)
    action = decision(groups, pairs) if split == "dev" else dict(action="evaluated", selected=None)
    if not coverage_ok and split == "dev":
        action.update(action="stop", selected=None, reason="F coverage")
    summary = dict(version="2.2.5", split=split, runs=runs, coverage_ok=coverage_ok,
                   decision=action, test_intervals=test)
    write_csv(root/"edge_cases.csv", [r for rows in groups.values() for r in rows])
    write_csv(root/"edge_windows.csv", windows)
    write_csv(root/"edge_segments.csv", spans)
    write_csv(root/"edge_pairs.csv", pairs)
    (root/"edge_summary.json").write_text(json.dumps(summary, allow_nan=False, indent=2), encoding="utf8")
    return summary


if __name__ == "__main__":
    result = main(Path(sys.argv[1]))
    for name, run in result["runs"].items():
        print(name, "coverage", run["edge_coverage"], "hits", run["all"]["hit"],
              "Air", {k: run["Air"][k] for k in ("grasp", "drop", "clean")})
    print(result["decision"])
