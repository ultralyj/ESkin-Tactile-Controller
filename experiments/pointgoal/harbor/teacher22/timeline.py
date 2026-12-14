"""Air transport event timing in the v2.2 evaluation replays. No simulation."""
from pathlib import Path
import csv
import sys

import numpy as np


def event_times(path):
    with np.load(path) as data:
        arms = data["armor_impulse_Ns"][:, :, :2] + data["armor_impulse_Ns"][:, :, 2:4]
        both = (arms[..., 0] > 2e-5).all(-1) & (arms[..., 1] > 0).all(-1)
        up = both & (data["height_m"] > .05)
        drops = data["dropped"]
        initial, goals = data["start"], data["goal"]
        xy = data["box_pose_50hz"][..., :2]
        for i, end in enumerate(data["steps"]):
            if data["task"][i] != "Air":
                continue
            lifts = np.flatnonzero(up[:end, i])
            falls = np.flatnonzero(drops[:end, i])
            result = dict(group=path.stem, case=i, success=int(data["success"][i]),
                          lifted=int(lifts.size > 0), first_lift_s=None,
                          first_drop_s=(falls[0]+1)/50 if falls.size else None,
                          lift_to_drop_s=None, pre_drop_best_progress=None,
                          final_loss_to_drop_s=None)
            if lifts.size:
                start = lifts[0]
                result["first_lift_s"] = (start+1)/50
                if falls.size and falls[0] > start:
                    stop = falls[0]
                    vec = goals[i, :2] - initial[i, :2]
                    supported = np.flatnonzero(both[start:stop+1, i]) + start
                    projected = (xy[supported, i] - xy[start, i]) @ vec / (vec @ vec)
                    result.update(lift_to_drop_s=(stop-start)/50,
                                  pre_drop_best_progress=float(projected.max()),
                                  final_loss_to_drop_s=(stop-supported[-1])/50)
            yield result


def write_csv(folder, output):
    paths = [folder / (tag + ".npz") for tag in ("T0", "A", "B", "C", "D")]
    rows = [row for p in paths if p.exists() for row in event_times(p)]
    writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    write_csv(Path(sys.argv[1]), sys.stdout)
