"""3.4.1. Re-score archived pilots after correcting the terminal streak."""
import json
from pathlib import Path
import sys

import numpy as np

from .experiment import score
from .night import F, regressions, totals


def summarize(root):
    base = None
    result = {}
    for name in ("F","joint","brake","arm"):
        doc = json.loads((root/f"{name}.json").read_text(encoding="utf8"))
        with np.load(root/f"{name}.npz") as z:
            data = dict(z)
        if base is None:
            base = data
        for key in ("initial_qpos","target_world","scoring_points","scoring_goal","size"):
            np.testing.assert_array_equal(base[key],data[key])
        rows = score(data)
        if name == "F":
            baseline = rows
        diff = regressions({F:baseline, name:rows}, name, doc["seed"])
        changes = {key:[a["case"] for a,b in zip(rows,baseline) if a[key] and not b[key]]
                   for key in ("clean","settled")}
        result[name] = dict(seconds=doc["seconds"], totals=totals(rows), gains=changes,
                            regressions=diff, contacts=json.loads((root/f"{name}.contacts.json").read_text()),
                            cases=rows)
        print(name, totals(rows), changes, len(diff), flush=True)
    (root/"paired.json").write_text(json.dumps(dict(version="3.4.1", results=result),
                                               indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
