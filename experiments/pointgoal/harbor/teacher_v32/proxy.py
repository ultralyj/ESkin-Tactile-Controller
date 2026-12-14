"""v3.2.0. Check whether hindsight two-second progress is a reliable teacher label."""
from pathlib import Path
import json

root = Path(__file__).resolve().parents[1]/"runs"
data = json.loads((root/"pointgoal-v31-local01/B2/decision.json").read_text())
out = {}
for stage, rec in data["stages"].items():
    branches = {k:v for k,v in rec["branches"].items() if k != "pause"}
    rows = []
    for i in range(rec["count"]):
        options = [(b["reps"][0]["pairs"][i]["progress_delta_m"], name)
                   for name, b in branches.items() if b["reps"][0]["pairs"][i]["changed"]]
        gain, name = max(options+[(0., "F")])
        if gain <= .000001:
            continue
        a,b = [rep["pairs"][i] for rep in branches[name]["reps"]]
        assert a["source"] == b["source"]
        rows.append(dict(source=a["source"], name=name, first_m=gain, repeat_m=b["progress_delta_m"],
                         changed=b["changed"], safe=b["safe"], clean=b["gained_clean"],
                         lost_clean=b["lost_clean"], win=b["win"]))
    out[stage] = dict(count=rec["count"], selected=len(rows),
                      **{k:sum(r[k] for r in rows) for k in ("changed","safe","clean","lost_clean","win")})
    print(stage,out[stage])
    out[stage]["rows"] = rows
(root/"teacher-v32-bench01/proxy.json").write_text(json.dumps(out,indent=2),encoding="utf8")
