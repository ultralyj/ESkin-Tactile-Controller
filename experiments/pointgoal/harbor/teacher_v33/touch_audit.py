"""3.3.2. Read-only contact geometry reconstruction for point-policy demonstrations.

Evaluate the pre-command pose at a 20 ms cadence. Physical forces come only
from the saved simulator impulses; native forward calls supply contact names.
No claim about the unobserved 2 ms substeps is made.
"""
from collections import Counter
from pathlib import Path
import sys

import mujoco
import numpy as np
import torch

from harbor.pointgoal.core import sha
from tacdex.model import build_model
from tacdex.skin_sensors import SkinLayout
from .evidence import read, save
from .point_set import audit_file, STRIDE


def surface_gap(centers, half):
    """Distance from points outside an oriented box to its solid in box coordinates."""
    return np.linalg.norm(np.maximum(np.abs(centers)-half, 0.), axis=1)


def stamps(steps, substeps, period):
    # For a completed sensor exposure, count only available 20 ms poses in its window.
    at = steps*substeps//period*period
    return ((at-period+substeps-1)//substeps, at//substeps)


def verify(root, name):
    dest = root/("touch-"+name+".json")
    if dest.exists():
        raise ValueError("Report already exists")
    x, flag, doc = audit_file(root, name)
    flag = flag.numpy()
    skin = x[:, -58:-14].numpy()
    positive = skin[:, :42].max(1) > 0
    ids, frames = map(np.array, zip(*[(r["source"], k*STRIDE)
                              for r in doc["index"] for k in range(r["count"])]))
    with np.load(root/name/"ground.npz") as z:
        q, size, initial, load = z["qpos"], z["size"], z["initial_qpos"], z["armor_impulse_Ns"]
    model, _ = build_model(sensors=False)
    d = mujoco.MjData(model)
    layout = SkinLayout(model)
    sites = layout.sites
    bodies = model.site_bodyid[sites]
    pads = np.array([model.geom("pad_"+k).id for k in layout.arm_touch_names])
    box, geom = model.body("box").id, model.geom("carton").id
    if (len(sites) != 672 or (model.site_pos[sites] != 0.).any() or
            (model.geom_pos[pads] != 0.).any() or not np.array_equal(bodies, model.geom_bodyid[pads])):
        raise ValueError("Contact centers require new transforms")
    radius = float(model.geom_size[pads, 0].max())
    sphere = float(model.site_size[sites, 0].max())
    substeps = round(.020/model.opt.timestep)
    period = layout.period
    ready = frames*substeps >= period
    age = (frames*substeps % period * model.opt.timestep).astype(np.float16)
    if (not np.array_equal(ready, skin[:, 42].astype(bool))
            or not np.array_equal(age, skin[:, 43]) or not flag.any()
            or not ready[flag].all() or (frames[flag] <= 0).any()):
        raise ValueError("Check demonstration timestamps or skin frame readiness")
    sensors = np.flatnonzero(skin[:, :42].max(0)>0).tolist()
    forces = load[frames[flag]-1, ids[flag], :2]/.020
    contacts = Counter()
    cache = {}

    def measure(source, t, record=False):
        key = (int(source), int(t))
        if key in cache and not record:
            return cache[key]
        half = size[source]/2
        d.qpos[:] = q[t-1, source] if t else initial[source]
        if record:
            model.geom_size[geom] = half
            model.geom_aabb[geom, 3:] = half
            model.geom_rbound[geom] = np.linalg.norm(half)
            mujoco.mj_forward(model, d)
            names = {model.geom(int(sum(c.geom)-geom)).name for c in d.contact if geom in c.geom}
            contacts.update(names)
        else:
            mujoco.mj_kinematics(model, d)
        centers = (d.xpos[bodies]-d.xpos[box])@d.xmat[box].reshape(3, 3)
        cache[key] = float(surface_gap(centers, half).min())
        return cache[key]

    def summary(gaps):
        if not len(gaps):
            return dict(n=0)
        g = np.array(gaps)
        return dict(n=len(g), min_mm=1000*float(g.min()), median_mm=1000*float(np.median(g)),
                    in_pad=int(np.sum(g <= radius)), in_site=int(np.sum(g <= sphere)))

    current = [measure(j, t, True) for j,t in zip(ids[flag], frames[flag])]
    touched = [measure(j,t) for j,t in zip(ids[positive], frames[positive])]
    seen = set()
    for j, t in zip(ids[flag], frames[flag]):
        a, b = stamps(t, substeps, period)
        seen.update((j, fr) for fr in range(a, b+1))
    windows = [measure(j,fr) for j,fr in sorted(seen)]
    report = dict(version="3.3.2", pool=doc["pool"], data_sha=doc["sha"], code_sha=sha(Path(__file__)),
        frame_ms=20, substep_ms=model.opt.timestep*1000, sensor_period_ms=period*model.opt.timestep*1000,
        measured_boards=sensors, n_taxels=len(pads), pad_mm=radius*1000, site_mm=sphere*1000,
        ready_and_age_match=True, intervention_touch=int(positive[flag].sum()),
        prior_forearm_normal_N=forces[:, :, 0].mean(0).tolist(),
        prior_forearm_vertical_N=forces[:, :, 1].mean(0).tolist(),
        bilateral_prior_normal=int((forces[:, :, 0] > 0).all(1).sum()),
        changed=summary(current), exposure_poses=summary(windows), touch_positive=summary(touched),
        contacts=dict(contacts), note="Contact names reconstructed at pre-action pose only, not substep forces")
    save(dest, report)
    print(report, flush=True)


if __name__ == "__main__":
    root, name = sys.argv[1:]
    torch.set_num_threads(2)
    verify(Path(root), name)
