"""Localize carry failures using only paired training rollouts, without fitting."""
from pathlib import Path
import sys

import numpy as np

from .evidence import read, save
from .learn import load
from .turn import NAMES


def summarize(rows):
    result = {}
    for outcome in sorted({r["outcome"] for r in rows}):
        group = [r for r in rows if r["outcome"] == outcome]
        valid = [r for r in group if r["heading_rad"] is not None]
        entry = dict(n=len(group), both_slots_triggered=len(valid))
        for key in ("heading_rad", "arrival_rad", "until_change_or_loss_s", "xy_at_change_or_loss_m",
                    "remaining_at_trigger_s", "min_error_m"):
            values = [r[key] for r in group if r[key] is not None]
            if values:
                entry[key] = float(np.median(values))
        result[outcome] = entry
    return result


def inspect(root, name):
    src = root/name
    spec, records = read(src/"spec-turn.json"), read(src/"records.json")
    if (not (spec["pool"] == "batch00" or spec["pool"].startswith("additional"))
            or read(root/(name+"-end.json"))["result"] != "timing_verified"
            or spec["njmax"] != 512 or spec["names"] != list(NAMES)):
        raise ValueError("Need verified training-only turn replays")
    x = load(src/"trigger.pt")["x"].numpy()
    output = []
    for start in range(0, len(records), 170):
        path = src/f"trace-{start}"
        rows = read(path.with_suffix(".json"))
        with np.load(path.with_suffix(".npz")) as z:
            ctrl, gate, pose, goal, steps = (z[k] for k in ("ctrl","gate","box_pose_50hz","goal","steps"))
        for j in range(2, len(rows), 3):
            i = start+j//3
            rec, y = records[i], rows[j]
            t = rec["trigger"][2]
            if t < 0:
                continue
            if t == 0 or rec["source"] != y["source"] or not gate[t,j]:
                raise ValueError("Unexpected trigger or source")
            end = int(steps[j])
            live = gate[t:end,j]
            moved = np.abs(ctrl[t:end,j,2:]-ctrl[t-1,j,2:]).max(1) > .0001
            change = np.flatnonzero(live & moved)
            first = int(t+change[0]) if len(change) else None
            stop = y["loss"] if y["loss"] is not None else end
            if stop <= t:
                raise ValueError("Trigger after loss")
            at = first if first is not None else stop-1
            label = "clean" if y["clean_carry"] else "dropped" if y["dropped"] else "other"
            when = "changed" if first is not None else "held"
            has = rec["trigger"][0] >= 0
            output.append(dict(source=y["source"], trigger=t, servo_change=first, stop=stop,
                outcome=label+"_"+when, heading_rad=float(x[i,3]) if has else None,
                arrival_rad=float(x[i,5]) if has else None, remaining_at_trigger_s=(1000-t)*.02,
                min_error_m=y["min_error_m"], until_change_or_loss_s=(at-t)*.02,
                xy_at_change_or_loss_m=float(np.linalg.norm(pose[at,j,:2]-goal[j,:2]))))
    pairs = [(r["trigger"][1], r["trigger"][2]) for r in records]
    delays = [abs(a-b) for a,b in pairs if min(a,b) >= 0]
    report = dict(version="3.3.3", name=name, activated=len(output), groups=summarize(output),
        common=len(delays), unequal_trigger=sum(d>0 for d in delays), max_delta_ticks=max(delays),
        single_trigger=sum(min(a,b)<0<=max(a,b) for a,b in pairs),
        note="Angles from paired F at its trigger. Servo departure is a proxy for handover, not a commanded phase log.",
        cases=output)
    dest = root/("handover-"+name+".json")
    if dest.exists():
        raise ValueError("Evidence already saved")
    save(dest, report)
    print({k:v for k,v in report.items() if k not in ("cases", "groups")})
    print({k:r["n"] for k,r in report["groups"].items()})


if __name__ == "__main__":
    root, source = sys.argv[1:]
    inspect(Path(root), source)
