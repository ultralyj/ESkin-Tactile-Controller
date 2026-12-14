"""v2.2.4 paired comparisons on common grasps; all Air cases remain the primary denominator."""
import csv
import json
from pathlib import Path
import sys

import numpy as np


def main(root):
    spec = json.loads((root/"spec.json").read_text())
    with (root/"cases.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    with (root/"contacts.csv").open(encoding="utf8") as f:
        depth = {(r["tag"], r["case"]): float(r["depth_cm"]) for r in csv.DictReader(f) if r["depth_cm"]}
    air = {}
    for r in rows:
        if r["task"] != "Air":
            continue
        seed, mode = r["tag"].split("-")
        air.setdefault(mode, {})[(seed, r["case"])] = r
    results = {}
    for mode in spec["modes"]:
        base, live = air["F"], air[mode]
        assert base.keys() == live.keys()
        keys = [k for k in live if live[k]["grasp"] == base[k]["grasp"] == "1"]
        both = [k for k in keys if all((x[k]["tag"], k[1]) in depth for x in (base, live))]
        series = []
        for source in (base, live):
            def samples(field):
                return np.array([float(source[k][field]) for k in keys])
            series.append(dict(drops=int(samples("drop").sum()), clean=int(samples("clean").sum()),
                               down3_cm=float(np.median(samples("down3_cm"))) if keys else None,
                               integrated_cm=float(np.median(samples("integrated_cm"))) if keys else None,
                               depth_cm=float(np.median([depth[(source[k]["tag"], k[1])] for k in both]))
                               if both else None))
        pairs = dict(n=len(keys), depths=len(both), F=series[0], candidate=series[1],
                     avoided=[k for k in keys if base[k]["drop"] == "1" and live[k]["drop"] == "0"],
                     new_drop=[k for k in keys if base[k]["drop"] == "0" and live[k]["drop"] == "1"],
                     clean=[k for k in live if live[k]["clean"] == "1"])
        results[mode] = pairs
        print(mode, "common", len(keys), "drops", *(s["drops"] for s in series),
              "clean (all)", pairs["clean"])
    (root/"paired.json").write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
