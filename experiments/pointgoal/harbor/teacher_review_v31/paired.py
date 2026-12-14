"""v1.0. Paired closure effects, travel and contact timing in archived v3 runs."""
from pathlib import Path
import json

import numpy as np

OUT = Path(__file__).resolve().parent
DATA = OUT.parent / "runs/pointgoal-v3-local01"


def first(mask, count=1):
    if len(mask) < count:
        return None
    hits = np.flatnonzero(np.convolve(mask, np.ones(count), "valid") == count)
    return int(hits[0]) if len(hits) else None


def median(x):
    return round(float(np.median(x)), 4) if len(x) else None


def closure(rep):
    base = DATA / f"p1/search-{rep}"
    scores = json.loads(base.with_suffix(".json").read_text())
    with np.load(base.with_suffix(".npz")) as d:
        i = np.arange(288, 576, 9)
        j = i+1
        b = d["branch_frame"][i]
        assert np.array_equal(b, d["branch_frame"][j])
        assert np.array_equal(d["source"][i], d["source"][j])
        assert np.all(np.minimum(d["steps"][i], d["steps"][j]) >= b+20)
        t = b[:, None]+np.arange(10, 20)
        arms = d["armor_impulse_Ns"][:, :, :4].sum(2)/.02
        change, vertical = (arms[t, j[:, None]]-arms[t, i[:, None]]).mean(1).T
        q = d["qpos"]
        assert np.allclose(q[b-1, i], q[b-1, j])
        def distance(x):
            diff = x[t, j[:, None]]-x[t, i[:, None]]
            return median(1000*np.linalg.norm(diff, axis=2).mean(1))
        actions = d["offset"]
        reached = sum(np.any(np.all(np.isclose(actions[s:min(s+100, d["steps"][k]), k],
                                                  [.8, 0]), axis=1)) for s, k in zip(b, j))
        def clean(idx):
            return [int(d["source"][k]) for k in idx if scores[k]["clean_carry"]]
        return dict(n=len(i), reached=int(reached), increased=int(sum(change>0)),
                    vertical_sum_change_N=median(vertical),
                    vertical_change_quartiles_N=np.percentile(vertical,[25,75]).round(4).tolist(),
                    F_vertical_sum_N=median(arms[t, i[:, None], 1].mean(1)),
                    normal_sum_change_N=median(change), q_l2_mrad=distance(q[:, :, 17:29]),
                    ctrl_l2_mrad=distance(d["ctrl"][:, :, 2:]), F=clean(i), squeeze=clean(j))


def travel(name):
    panel = name.startswith("panel")
    with np.load(DATA / (name+".npz")) as d:
        keys = ["steps", "armor_impulse_Ns", "prior_load", "dropped", "goal", "box_pose_50hz"]
        if panel:
            keys += ["slip_m_s", "gate_open", "task"]
        data = {k:d[k] for k in keys}
    paths, gains, ahead, delays, windows, gates = [], [], [], [], [], []
    for i, n in enumerate(data["steps"]):
        if panel and data["task"][i] != "Air":
            continue
        drop = first(data["dropped"][:n, i])
        if drop is None:
            continue
        a = data["armor_impulse_Ns"][:n, i]
        dual = ((a[:, :2, 0]+a[:, 2:4, 0]) > 2e-5).all(1)
        load = data["prior_load"][:n, i]
        start = first(load)
        assert start is not None
        end = start+first(~dual[start:], 5)
        stop = min(drop, end)
        xy = data["box_pose_50hz"][start:stop, i, :2]
        paths.append(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())
        gap = np.linalg.norm(xy-data["goal"][i, :2], axis=1)
        gains.append(gap[0]-gap[-1])
        if panel:
            on = start-1
            loss = on+first(~load[start:], 5)
            ahead.append((end-loss)/50)
            delays.append((drop-np.flatnonzero(load[:drop])[-1])/50)
            if end-on >= 50:
                slip = data["slip_m_s"][on:end, i].min(1)*100
                windows.append([np.median(slip[:25]), np.median(slip[-25:])])
                gates.extend(data["gate_open"][end-25:end, i])
    result = dict(drops=len(gains), farther=int(sum(x<0 for x in gains)),
                  path_m=median(paths), gap_reduction_m=median(gains))
    if panel:
        result.update(support_lost_first=sum(x>0 for x in ahead), lead_s=median(ahead),
                      last_prior_to_drop_s=median(delays), pairs=len(windows),
                      min_slip_cm_s=list(map(median, zip(*windows))),
                      worsening=sum(bool(y<x) for x, y in windows),
                      open_frames=int(sum(gates)), total_frames=len(gates))
    return result


if __name__ == "__main__":
    names = ["p1/floor-0-0", "p1/floor-0-1", "panel/F", "panel/Frepeat",
             "panel/G192", "panel/C192", "panel/D192", "panel/S192"]
    controls = [closure(r) for r in (0, 1)]
    saved = set.intersection(*(set(r["squeeze"])-set(r["F"]) for r in controls))
    results = dict(version="1.0", closure=controls, repeated_new_clean=sorted(saved),
                   travel={k:travel(k) for k in names})
    print(json.dumps(results, indent=2))
    (OUT/"paired.json").write_text(json.dumps(results, indent=2)+"\n", encoding="utf-8")
