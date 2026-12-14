"""v3.4.1-A1. Audit simultaneous forearm pressure around load-bearing instants.

A skin exposure lasts 25 physics steps, while 50 Hz poses are 10 steps apart.
The saved poses only sample the exposure. They cannot establish simultaneity
at 2 ms resolution or recover forces by individual collision surface.
"""
from collections import Counter
import sys
from pathlib import Path

import mujoco
import numpy as np

from tacdex.model import build_model
from tacdex.armor_metrics import surface_groups
from .audit_night import VERSION, SCHEME, read, save, require


def exposure_ticks(tick):
    """Completed control instants in (start, end], using one-based tick counts."""
    end = (tick*10//25)*25
    return list(range((end-25)//10+1,end//10+1))


class ContactNames:
    def __init__(self):
        self.model, _ = build_model(sensors=False)
        self.data = mujoco.MjData(self.model)
        self.carton = self.model.geom("carton").id
        self.groups = surface_groups(self.model)
        self.names = [self.model.geom(i).name for i in range(self.model.ngeom)]
        require(abs(self.model.opt.timestep-.002)<1e-9,"physics time step")

    def inspect(self, size, q):
        model, data, g = self.model, self.data, self.carton
        half = size/2
        model.geom_size[g] = half
        model.geom_aabb[g,3:] = half
        model.geom_rbound[g] = np.linalg.norm(half)
        data.qpos[:] = q
        mujoco.mj_forward(model,data)
        ids = {int(sum(c.geom)-g) for c in data.contact if g in c.geom}
        def sides(starts):
            return sorted({int(self.groups[j]) for j in ids
                           if self.groups[j] in (0,1) and self.names[j].startswith(starts)})
        return dict(pad=sides("pad_"),shell=sides(("cover_","contact_","l_armor_forearm_","r_armor_forearm_")),
                    wrist=any(int(self.groups[j])==5 for j in ids),
                    geoms=sorted(self.names[j] for j in ids))


def windows(path, batches, contacts):
    doc = read(path)
    with np.load(path.with_suffix(".npz")) as z:
        q = z["qpos"]
        a = z["armor_impulse_Ns"]
        arms = a[:,:,:2] + a[:,:,2:4]
        dual = (arms[:,:,:,0]>2e-5).all(2) & (arms[:,:,:,1]>0).all(2)
        support = dual & (z["height_m"]>.05)
        fresh,force = z["fresh"],z["forearm_N"]
        received = fresh & (force>0).all(2) & (np.arange(len(q))[:,None]<z["steps"])
        speeds, size = z["speeds"],z["size"]
        changed, dropped = z["changed"],z["dropped"]
    events = []
    for t,i in zip(*np.nonzero(received & support)):
        tick = int(t)+1
        row = doc["rows"][i]
        stamps = exposure_ticks(tick)
        observed = {s:contacts.inspect(size[i],q[s-1,i]) for s in stamps}
        end = int(row["end"])
        recent = np.flatnonzero(fresh[:tick,i])[-10:]
        next_drop = np.flatnonzero(dropped[:end,i])
        # Consecutive support through the last 25 control cycles, plus ten
        # distinct 50 ms readings. Neither is an imputation between samples.
        sustained = bool(tick>=25 and len(recent)==10 and received[recent,i].all()
                         and support[tick-25:tick,i].all())
        events.append(dict(batch=path.stem,case=int(i),tick=tick,force_N=force[t,i].tolist(),
                           box_speed_m_s=float(speeds[t,i,2]),base_speed_m_s=float(speeds[t,i,0]),
                           airborne_vertical_N=(arms[t,i,:,1]/.02).tolist(),
                           changed_before=bool(changed[:t,i].any()),sustained=sustained,
                           bilateral_same_pose=any(len(o["pad"])==2 for o in observed.values()),
                           bilateral_in_window=len({k for o in observed.values() for k in o["pad"]})==2,
                           first_drop=int(next_drop[0]+1) if len(next_drop) else None,
                           clean=row["clean"], settled=row["settled"],geometry=observed))
    require(len(events)==batches["totals"]["dual"], "dual count drift")
    return events


def audit(root):
    output = root/"audit"
    launch = read(output/"launch.json")
    require(launch["version"]==VERSION,"audit version")
    complete = {int(seed) for seed in read(output/"cases.json")}
    contacts = None
    totals = Counter()
    finished = Counter()
    events = []
    for path in sorted((output/"batches").glob("*.json")):
        m = SCHEME.fullmatch(path.stem)
        if not m:
            continue
        batch = read(path)
        stats = batch["totals"]
        selected = int(m[2]) in complete
        for target in ([totals,finished] if selected else [totals]):
            target.update(dict(batches=1, **{k:stats[k] for k in ("fresh","dual","any_touch")}))
            for r in batch["rows"]:
                target.update({k:r[k] for k in ("moving_samples","moving_any","moving_dual")})
        if not stats["dual"]:
            continue
        p = output/"pressure"/path.name
        if p.exists():
            data = read(p)
            require(data["sha"] == batch["npz_sha"],"stale sensor analysis")
            rows = data["events"]
        else:
            if contacts is None:
                contacts = ContactNames()
            rows = windows(root/path.name,batch,contacts)
            save(p,dict(version=VERSION,sha=batch["npz_sha"],events=rows))
        for r in rows:
            for target in ([totals,finished] if selected else [totals]):
                target.update({k:int(r[k]) for k in ("sustained","bilateral_in_window",
                              "bilateral_same_pose","clean","settled","changed_before")})
            events.append(dict(in_complete_pool=selected,**r))
    result = dict(version=VERSION,all_batches=totals,complete_pools=finished,events=events)
    save(output/"pressure.json",result)
    print("Skin",dict(totals))


if __name__=="__main__":
    audit(Path(sys.argv[1]))
