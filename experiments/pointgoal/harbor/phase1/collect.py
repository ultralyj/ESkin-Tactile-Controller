"""Phase 1 v1.0. Aggregate the 4 x 3 matched experiments without pooling seeds."""

import argparse
import json
from pathlib import Path
import statistics
from . import manifest_sha256


GROUPS = "ABCD"
SEEDS = (101, 202, 303)
STEPS = ("0", "250", "500", "1000", "1500")
METRICS = ("armor_carry", "first_try", "airborne", "armor_transport", "dropped",
           "chassis_touched", "endpoint_loaded")
DIAGNOSTICS = ("floor_recontact", "regrasp", "dropped_after_airborne", "transport_and_dropped")
CASES = 128


def read_scores(paths):
    data = {}
    sources = {}
    digests = set()
    protocols = set()
    fingerprint = manifest_sha256()
    for path in paths:
        file = path / "scores.json" if path.is_dir() else path
        result = json.loads(file.read_text(encoding="utf-8"))
        if result.get("manifest_sha256") != fingerprint:
            raise ValueError(f"{file}: use the training bundle for aggregation")
        group, seed = result["group"], result["seed"]
        key = group, seed
        if group not in tuple(GROUPS) or seed not in SEEDS or result["smoke"] is not False:
            raise ValueError(f"{file}: invalid group, seed or smoke test")
        if result.get("valid_for_comparison", True) is not True:
            raise ValueError(f"{file}: scores are not valid for comparison")
        protocols.add((result.get("version"), result.get("evaluation_seed")))
        if key in data:
            raise ValueError(f"{file}: duplicate {key}, select one completed job per group/seed")
        digest = result["start_sha256"]
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError(f"{file}: invalid start hash")
        digests.add(digest)
        steps = result["milestones"]
        if set(steps) != set(STEPS):
            raise ValueError(f"{file}: expected milestones {STEPS}")
        for step, row in steps.items():
            if row["count"] != CASES:
                raise ValueError(f"{file}: expected {CASES} carry cases at {step}")
            for metric in METRICS + tuple(k for k in DIAGNOSTICS if k in row):
                if type(row[metric]) is not int or not 0 <= row[metric] <= CASES:
                    raise ValueError(f"{file}: invalid {metric} at {step}")
            for task in ("Lift", "Short"):
                if task in row:
                    diagnostic = row[task]
                    if diagnostic["count"] != 16 or not 0 <= diagnostic["first_try"] <= diagnostic["success"] <= 16:
                        raise ValueError(f"{file}: invalid {task} at {step}")
        data[key] = steps
        sources[f"{group}-{seed}"] = dict(file=str(file), resume_steps=result["resume_steps"])
    if len(digests) != 1:
        raise ValueError("Expected one common start SHA-256 across all jobs")
    if len(protocols) != 1:
        raise ValueError("Mixed evaluation seeds or versions")
    return data, sources, digests.pop()


def summarize(counts, cases=CASES):
    mean = statistics.mean(counts.values())
    return {
        "by_seed": counts,
        "mean_count": mean,
        "median_count": statistics.median(counts.values()),
        "range_count": [min(counts.values()), max(counts.values())],
        "sample_sd_count": statistics.stdev(counts.values()) if len(counts) > 1 else None,
        "mean_percent": 100 * mean / cases,
    }


def collect(paths, partial=False):
    data, sources, digest = read_scores(paths)
    missing = [f"{g}-{s}" for g in GROUPS for s in SEEDS if (g, s) not in data]
    if missing and not partial:
        raise ValueError(f"Missing {', '.join(missing)}. Use --partial for an interim summary.")
    groups = {}
    for group in GROUPS:
        seeds = [s for s in SEEDS if (group, s) in data]
        if not seeds:
            continue
        groups[group] = {}
        for step in STEPS:
            rows = {s: data[group, s][step] for s in seeds}
            metrics = {field: summarize({s: rows[s][field] for s in seeds}) for field in METRICS}
            for field in DIAGNOSTICS:
                if all(field in row for row in rows.values()):
                    metrics[field] = summarize({s: rows[s][field] for s in seeds})
            for task in ("Lift", "Short"):
                if all(task in row for row in rows.values()):
                    metrics[task] = {"cases_per_seed": 16}
                    for field in ("success", "first_try"):
                        metrics[task][field] = summarize({s: rows[s][task][field] for s in seeds}, 16)
            metrics["strict_change_from_0"] = summarize({
                s: rows[s]["armor_carry"] - data[group, s]["0"]["armor_carry"] for s in seeds
            })
            pairs = {s: rows[s]["armor_carry"] - data["A", s][step]["armor_carry"]
                     for s in seeds if ("A", s) in data}
            if group != "A" and pairs:
                metrics["strict_change_from_A"] = summarize(pairs)
            groups[group][step] = metrics
    return {"version": "1.0", "manifest_sha256": manifest_sha256(),
            "complete": not missing, "missing": missing, "sources": sources,
            "start_sha256": digest, "cases_per_seed": CASES, "groups": groups}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jobs", type=Path, nargs="+")
    parser.add_argument("--partial", action="store_true", help="Allow a subset of completed jobs")
    args = parser.parse_args()
    try:
        print(json.dumps(collect(args.jobs, args.partial), indent=2, ensure_ascii=False))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
