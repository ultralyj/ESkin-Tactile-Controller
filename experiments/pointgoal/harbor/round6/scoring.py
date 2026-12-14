"""Round 6 v1.1. Preserve the archived round-4 carry audit for all milestone iterations."""
import numpy as np


def evaluate_branch(r4, driver, iteration, parent, branch, checkpoint, splits, reference):
    groups = {}
    for split in splits:
        folder = parent / branch / split
        folder.mkdir(parents=True)
        print("EVALUATING", branch, split, checkpoint, flush=True)
        r4.execute([driver, "evaluate", checkpoint, branch, split, folder], folder / "eval.log")
        r4.execute(["tests/audit_carry.py", folder], folder / "audit.json")
        report, audit = r4.read(folder / "evaluation.json"), r4.read(folder / "audit.json")
        n = 24 if split == "fixed" else 96
        r4.check(report["trained_updates"] == iteration and
              report["split"] == audit["split"] == split and len(report["cases"]) == n, "Unexpected run")
        online = {r["case"]: r for r in report["cases"] if r["task"] == "Carry"}
        r4.check(set(online) == set(range(n//3, 2*n//3)), "Missing carry cases")
        other = reference.get(split)
        with np.load(folder / "replay.npz") as replay:
            if other:
                with np.load(other / "replay.npz") as prior:
                    for key in ("size", "start", "goal", "rotation", "scoring_points", "scoring_goal",
                                "box_weight_N", "load_groups"):
                        r4.check(np.array_equal(replay[key], prior[key]), f"Scenario mismatch: {split}/{key}")
            loads, weights = replay["armor_impulse_Ns"], replay["box_weight_N"]
            names = list(replay["load_groups"])
        with np.load(folder / "diagnostics_50hz.npz") as diagnostics:
            first_drops = diagnostics["dropped_latched"]
            planned, actual = diagnostics["planned_gap_m"], diagnostics["actual_gap_m"]
        records = {}
        for entry in audit["cases"]:
            i = entry["case"]
            r = online[i]
            r4.check(all(bool(r[k]) == bool(entry[k]) for k in ("armor_carry", "chassis_touched", "endpoint_loaded")),
                  f"Audit disagrees on case {i}")
            row = {k: bool(entry[k]) for k in ("armor_carry", "armor_transport", "chassis_touched", "endpoint_loaded")}
            row.update(airborne=r["air_steps"] > 0, dropped=bool(r["dropped"]), progress_m=entry["armor_progress_m"])
            frames = np.flatnonzero(first_drops[:round(r["seconds"] * 50), i])
            r4.check(bool(len(frames)) == row["dropped"], f"Drop trace mismatch on {i}")
            if len(frames):
                t = int(frames[0])
                row["first_drop_s"] = (t + 1) / 50
                for label, lo, hi in (("pre400_200",20,10), ("pre200_100",10,5), ("pre100_0",5,0)):
                    sl = slice(max(0,t-lo), max(0,t-hi))
                    if sl.start == sl.stop:
                        continue
                    force = loads[sl,i].mean(0) * 50
                    left = force[[names.index(k) for k in ("left_forearm","left_upper")]].sum(0)
                    right = force[[names.index(k) for k in ("right_forearm","right_upper")]].sum(0)
                    row[label] = dict(left_N=left.tolist(), right_N=right.tolist(),
                        armor_over_weight=float((left[1]+right[1]+force[names.index("torso_armor"),1]) / weights[i]),
                        planned_gap_m=float(planned[sl,i].mean()), actual_gap_m=float(actual[sl,i].mean()))
            records[i] = row
        r4.check(set(records) == set(online), "Incomplete audit")
        counts = {k: sum(row[k] for row in records.values()) for k in
                  ("armor_carry","armor_transport","chassis_touched","endpoint_loaded","airborne","dropped")}
        groups[split] = dict(counts=counts, cases=records)
        r4.write(folder / "carry.json", groups[split])
        label = f"{parent.name}/{branch}/{split}"
        r4.progress("evaluating", scores={label: counts})
        print("SCORE", branch, split, counts, flush=True)
    return groups
