"""v2.2.4. Independent contact geometry check at the first supported replay pose."""
import csv
import json
from pathlib import Path
import sys

import mujoco
import numpy as np

from tacdex.armor_metrics import surface_groups
from tacdex.model import build_model


def measure(model, data, groups, replay, tag):
    geom = model.geom("carton").id
    box = model.body("box").id
    with np.load(replay) as d:
        q, size, pad = d["qpos"], d["size"], d["pad_z"]
        loads = d["armor_impulse_Ns"]
        arms = loads[:, :, :2] + loads[:, :, 2:4]
        support = ((arms[..., 0] > 2e-5).all(2) & (arms[..., 1] > 0).all(2)
                   & (d["height_m"] > .05) & (np.arange(len(q))[:, None] < d["steps"]))
        tasks = d["task"]
    for i in np.flatnonzero(support.any(0)):
        t = int(support[:, i].argmax())
        model.geom_size[geom] = size[i]/2
        model.geom_aabb[geom, 3:] = size[i]/2
        model.geom_rbound[geom] = np.linalg.norm(size[i])/2
        data.qpos[:] = q[t, i]
        mujoco.mj_forward(model, data)
        cap = size[i, 2]/2
        depths = [[], []]
        for c in data.contact:
            if geom not in c.geom or c.dist > 0:
                continue
            other = int(c.geom[0] if c.geom[1] == geom else c.geom[1])
            g = groups[other]
            if g < 4:
                coord = data.xmat[box].reshape(3, 3).T @ (c.pos-data.xpos[box])
                depths[g % 2].append(float(cap-coord[2]))
        yield dict(tag=tag, case=int(i), task=tasks[i], step=t+1, half_height_cm=100*float(cap),
                   pad_height_cm=100*float(pad[t, i].mean()),
                   bilateral=int(all(depths)), contacts=sum(map(len, depths)),
                   depth_cm=float(100*np.mean([np.median(x) for x in depths])) if all(depths) else None)


def main(root):
    spec = json.loads((root/"spec.json").read_text())
    model, _ = build_model()
    data, groups = mujoco.MjData(model), surface_groups(model)
    rows = []
    for mode in spec["modes"]:
        subset = []
        for seed in spec["seeds"]:
            tag = f"{seed}-{mode}"
            subset.extend(measure(model, data, groups, root/(tag+".npz"), tag))
        rows.extend(subset)
        air = [r for r in subset if r["task"] == "Air"]
        depth = [r["depth_cm"] for r in air if r["bilateral"]]
        print(mode, "Air valid/total, median depth cm", len(depth), len(air),
              round(float(np.median(depth)), 2) if depth else None)
    with (root/"contacts.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
