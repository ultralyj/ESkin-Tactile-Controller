"""3.4.0. Reconstruct contact names at supported fresh samples only."""
import json
from pathlib import Path
import sys

import mujoco
import numpy as np

from tacdex.model import build_model
from tacdex.armor_metrics import surface_groups


def audit(path):
    model, _ = build_model(sensors=False)
    data = mujoco.MjData(model)
    carton = model.geom("carton").id
    groups = surface_groups(model)
    names = [model.geom(i).name for i in range(model.ngeom)]
    with np.load(path) as z:
        q, size, steps = z["qpos"], z["size"], z["steps"]
        a = z["armor_impulse_Ns"]
        arms = a[:, :, :2]+a[:, :, 2:4]
        live = np.arange(len(q))[:, None] < steps
        mask = (live & z["fresh"] & (z["height_m"] > .05) &
                (arms[:, :, :, 0] > 2e-5).all(2) & (arms[:, :, :, 1] > 0).all(2))
    stats = dict(samples=int(mask.sum()), shell=0, pad=0, both_pads=0, wrist=0, shell_only=0)
    for t,i in zip(*np.nonzero(mask)):
        half = size[i]/2
        model.geom_size[carton] = half
        model.geom_aabb[carton, 3:] = half
        model.geom_rbound[carton] = np.linalg.norm(half)
        data.qpos[:] = q[t,i]
        mujoco.mj_forward(model, data)
        ids = {int(sum(c.geom)-carton) for c in data.contact if carton in c.geom}
        pads = {groups[j] for j in ids if groups[j] in (0,1) and names[j].startswith("pad_")}
        shells = {j for j in ids if groups[j] in (0,1) and names[j].startswith(("contact_", "cover_", "l_armor_forearm_", "r_armor_forearm_"))}
        stats["shell"] += int(bool(shells))
        stats["shell_only"] += int(bool(shells) and shells == ids)
        stats["pad"] += int(bool(pads))
        stats["both_pads"] += int(len(pads)==2)
        stats["wrist"] += int(any(groups[j]==5 for j in ids))
    print(path.name, stats, flush=True)
    path.with_suffix(".contacts.json").write_text(json.dumps(stats), encoding="utf8")


if __name__ == "__main__":
    for src in sys.argv[1:]:
        audit(Path(src))
