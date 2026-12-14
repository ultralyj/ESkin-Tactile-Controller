"""v3.4.1-A1. Independent CPU checks for completed night.py batches.

This module never imports the live controller, changes a score or decodes a
checkpoint. All its outputs are kept under the run's audit/ directory.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import shutil
import statistics

import numpy as np


VERSION = "3.4.1-A1"
F, R = "0-0", "-1000-0"
RISKS = ("chassis", "wrist", "tipped", "dropped", "landed", "regrasp")
KEYS = ("first", "clean", "settled", "fresh", "dual", "any_touch", "reward",
        "intervention", *RISKS)
STATIC = ("size", "start", "yaw", "goal", "rotation", "initial_error_m",
          "initial_qpos", "initial_pose", "scoring_points", "scoring_goal", "target_world")
SCHEME = re.compile(r"^(screen|repeat|dev)-(\d+)-(-?\d+)-(\d+)$")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".writing")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=1), encoding="utf8")
    tmp.replace(path)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def scene_hash(data):
    signature = hashlib.sha256()
    for k in STATIC:
        signature.update(data[k].tobytes())
    return signature.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def totals(rows):
    return {k:sum(r[k] for r in rows) for k in KEYS}


def first_true(x):
    return int(x.argmax()+1) if x.any() else 1000


def verify_batch(path, doc):
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as z:
        d = dict(z)
    require(d["error_m"].shape == (1000,128), "batch shape")
    require(all(np.isfinite(v).all() for v in d.values()), "nonfinite value")
    require(np.array_equal(d["qpos"][:,:,-7:-4],d["box_pose_50hz"][:,:,:3]), "qpos poses")
    require(np.abs(d["applied_action_50hz"]).max() <= 1.000001, "action range")
    require(np.abs(d["ctrl"][:,:,:2]).max() <= 10.00001, "wheel speed")
    # Under the 303-F normalization the maximum wheel command is 5.77 rad/s.
    # Thus a change in a protected drive coordinate is not lost to 10 rad/s clipping.
    v = d["applied_action_50hz"][:,:,12]*.35
    w = d["applied_action_50hz"][:,:,13]*.8
    wheels = np.stack(((v+w*.34375/2)/.0845, -(v-w*.34375/2)/.0845), axis=2)
    require(np.max(np.abs(wheels-d["ctrl"][:,:,:2]))<=2e-6, "wheel target reconstruction")
    expected_fresh = np.diff(np.arange(1001)*10//25) > 0
    require((d["fresh"] == expected_fresh[:,None]).all(), "stale skin frames")
    require(len(doc["rows"]) == 128, "missing rows")
    if not doc["brake_m"] and not doc["arm"]:
        require(not d["changed"].any(), "F changed")
    a = d["armor_impulse_Ns"]
    arms = a[:,:,:2] + a[:,:,2:4]
    dual = (arms[:,:,:,0] > 2e-5).all(-1)
    airborne = d["height_m"] > .05
    support = dual & airborne & (arms[:,:,:,1] > 0).all(-1)
    if not doc["arm"]:
        live = np.arange(1000)[:,None] < d["steps"]
        brake_ready = support[:-1] & (d["error_m"][:-1] < doc["brake_m"])
        require(not d["changed"][0].any() and
                not (d["changed"][1:] & live[1:] & ~brake_ready).any(), "ungated drive command")
    quiet = d["speeds"] < [.03,.10,.03,.10]
    close = d["error_m"] < .02
    good = support & quiet.all(-1) & close
    items = []
    for i,row in enumerate(doc["rows"]):
        tip = first_true(d["tipped"][:,i])
        hit = first_true(close[:,i])
        at = min(tip,hit)
        n = min(tip,hit+75,1000)
        require(at == d["first_end"][i] and n == d["steps"][i], f"endpoint {i}")
        def metrics(stop):
            touched = np.flatnonzero(dual[:stop,i])
            lifted = np.maximum.accumulate(airborne[:stop,i])
            risks = dict(chassis=bool(d["chassis_hit_50hz"][:stop,i].any()),
                         wrist=bool((d["wrist_end_N"][:stop,i] > 0).any()),
                         tipped=bool(d["tipped"][:stop,i].any()),
                         dropped=bool(d["dropped"][:stop,i].any()),
                         landed=bool(((a[1:stop,i,8,0] > 0) & lifted[:-1]).any()),
                         regrasp=bool((np.diff(touched)>5).any()))
            loaded = np.flatnonzero(support[:stop,i])
            direction = d["goal"][i,:2] - d["start"][i,:2]
            moved = False
            if loaded.size:
                xyz = d["box_pose_50hz"][:,i,:2]
                moved = float((xyz[stop-1]-xyz[loaded[0]]) @ direction / (direction @ direction)) >= .5
            first = bool(close[:stop,i].any())
            return first, bool(first and moved and not any(risks.values())), risks
        first,clean,_ = metrics(at)
        _,extended,risks = metrics(n)
        start = max(n-25,0)
        last = slice(start,n)
        misses = np.flatnonzero(~good[last,i])
        streak = int(n-start-(misses[-1]+1 if misses.size else 0))
        settled = clean and extended and streak == 25
        loaded = support[:n,i]
        valid = loaded & d["fresh"][:n,i]
        sensed = d["forearm_N"][:n,i] > 0
        progress = -np.diff(d["error_m"][:n,i]).astype(float)
        progress = float(np.clip(progress[loaded[:-1]&loaded[1:]].sum()/max(.02,float(d["initial_error_m"][i])), -1,1))
        reward = (1.5*progress + (2+streak/25)*(clean and extended) + 4*settled
                  - 2*any(risks[k] for k in RISKS[3:]) - 3*sum(risks[k] for k in RISKS[:3]))
        changed = np.flatnonzero(d["changed"][:n,i])
        expected = dict(case=i, first=first, clean=clean, settled=settled, end=n, quiet_ticks=streak,
                        intervention=len(changed), fresh=int(valid.sum()),
                        dual=int(sensed[valid].all(-1).sum()), any_touch=int(sensed[valid].any(-1).sum()), **risks)
        for k,v in expected.items():
            require(row[k] == v, f"{i} {k}: {row[k]} vs {v}")
        require(abs(reward-row["reward"]) < 1e-5 and abs(progress-row["progress"]) < 1e-5, f"{i} reward")
        # The 25 measurements overlap: keep failure modes separate.
        reasons = []
        if clean and not settled:
            checks = dict(too_late=bool(n-at+1 < 25), extended=not extended,
                          support=not loaded[last].all(), miss=not close[last,i].all())
            for j,key in enumerate(("base_v","base_w","box_v","box_w")):
                checks[key] = not quiet[last,i,j].all()
            reasons = [k for k,v in checks.items() if v]
        carried = valid & (d["speeds"][:n,i,0] > .03)
        items.append(dict(case=i, hit_tick=at if first else None, extended=extended,
                          changed_tick=int(changed[0]+1) if changed.size else None,
                          before_hold=bool(changed.size and changed[0] < start),
                          before_hit=bool(changed.size and changed[0] < at),
                          reasons=reasons, final_error_m=float(d["error_m"][n-1,i]),
                          loaded_ticks=int(loaded.sum()), moving_samples=int(carried.sum()),
                          moving_dual=int(sensed[carried].all(-1).sum()),
                          moving_any=int(sensed[carried].any(-1).sum())))
    return dict(version=VERSION, static=scene_hash(d), totals=totals(doc["rows"]),
                rows=items, json_sha=digest(path), npz_sha=digest(path.with_suffix(".npz")))


def compare(a,b,c,aux):
    # Action deltas are against the same-state reference. They are not proof of physical causality.
    result = Counter()
    cases = defaultdict(list)
    for i,(x,y,z,q) in enumerate(zip(a,b,c,aux,strict=True)):
        require(x["case"] == y["case"] == z["case"] == q["case"] == i, "case mismatch")
        for key,flag in (("changed_cases",z["intervention"]>0),
                         ("changed_before_hit",q["before_hit"] and z["first"]),
                         ("changed_before_hold",q["before_hold"] and z["settled"]),
                         ("post_clean",z["clean"] and q["extended"])):
            result[key] += int(flag)
        for k in ("clean","settled",*RISKS):
            positive = k in ("clean","settled")
            if x[k] != y[k]:
                result[f"F_disagree_{k}"] += 1
            if z[k] == positive and x[k] != positive and y[k] != positive:
                cases[f"gain_vs_both_{k}"].append(i)
                if positive and (q["before_hit"] if k == "clean" else q["before_hold"]):
                    cases[f"changed_gain_{k}"].append(i)
            if z[k] != positive and (x[k] == positive or y[k] == positive):
                cases[f"worse_vs_either_{k}"].append(i)
                if x[k] == y[k]:
                    cases[f"worse_vs_both_{k}"].append(i)
    result.update({key:len(v) for key,v in cases.items()})
    return dict(counts=dict(result), cases=dict(cases))


def eligible(trial, base):
    bad = [k for k in RISKS if trial[k]>base[k]]
    bad += [k for k in ("clean","settled") if trial[k]<base[k]]
    if trial["reward"] <= base["reward"]:
        bad.append("reward")
    if not trial["intervention"]:
        bad.append("no change")
    return bad


def inspect(root, full=False):
    audit = root/"audit"
    summary = read(root/"summary.json")
    launch = read(audit/"launch.json")
    for name,h in launch["sha256"].items():
        require(digest(Path(name)) == h.lower(), f"source changed {name}")
    found = defaultdict(dict)
    seconds = []
    for path in sorted(root.glob("*.json")):
        m = SCHEME.fullmatch(path.stem)
        if not m:
            continue
        stage,seed,mm,arm = m.groups()
        try:
            doc = read(path)
        except json.JSONDecodeError:
            if (datetime.now().timestamp()-path.stat().st_mtime) < 3:
                continue
            raise
        require(doc["seed"]==int(seed) and doc["arm"]==int(arm)
                and doc["brake_m"]==max(0,int(mm))/1000., f"metadata {path}")
        dest = audit/"batches"/path.name
        if dest.exists():
            previous = read(dest)
            require(previous["json_sha"]==digest(path) and
                    previous["npz_sha"]==digest(path.with_suffix(".npz")),f"archive changed {path}")
        if not dest.exists() or full:
            batch = verify_batch(path, doc)
            save(dest,batch)
        else:
            batch = previous
            require(batch["version"]==VERSION, f"stale audit {path}")
        pair = found[stage,int(seed)]
        if pair:
            require(next(iter(pair.values()))[1]["static"] == batch["static"], f"unmatched scenes {path}")
        pair[f"{mm}-{arm}"] = (doc["rows"],batch)
        seconds.append(doc["seconds"])
    combined = defaultdict(lambda:defaultdict(Counter))
    diagnostics = defaultdict(lambda:defaultdict(Counter))
    details = {}
    done = set()
    for entry in summary["stages"]:
        key = entry["stage"], entry["seed"]
        stage,seed = key
        require(key not in done, "duplicate seed")
        done.add(key)
        pool = found[key]
        require(len(pool) == len(entry["scores"]) and F in pool and R in pool, f"incomplete {key}")
        details[str(seed)] = {}
        for method,(rows,batch) in pool.items():
            mm,k = method.rsplit("-",1)
            # Float / int zeros in serialized tuple keys can differ.
            reported = entry["scores"][str((int(mm)/1000.,int(k)))]
            require(all(abs(batch["totals"][k]-v)<1e-6 for k,v in reported.items()), "invalid totals")
            combined[stage][method].update(batch["totals"])
            data = compare(pool[F][0],pool[R][0],rows,batch["rows"])
            details[str(seed)][method] = data["cases"]
            d = diagnostics[stage][method]
            d.update(data["counts"])
            for item in batch["rows"]:
                d.update(item["reasons"])
                d.update({k:item[k] for k in ("moving_samples","moving_dual","moving_any","loaded_ticks")})
    gate = {}
    for stage,scores in combined.items():
        gate[stage] = {k:{ref:eligible(v,scores[ref]) for ref in (F,R)}
                       for k,v in scores.items() if k not in (F,R)}
    clock = datetime.now().astimezone()
    current = dict(version=VERSION, time=clock.isoformat(timespec="seconds"), status=summary["status"],
                   batches=len(seconds), episodes=len(seconds)*128, complete=dict(Counter(x[0] for x in done)),
                   partial={str(k):len(v) for k,v in found.items() if k not in done},
                   median_s=round(statistics.median(seconds),2) if seconds else None,
                   free_gib=round(shutil.disk_usage(root).free/2**30,2),
                   combined=combined, diagnostics=diagnostics, exclusions=gate)
    save(audit/"cases.json",details)
    save(audit/"current.json",current)
    print({k:v for k,v in current.items() if k not in ("combined","diagnostics","exclusions")})
    for stage,v in combined.items():
        print(stage,"F and repeat",[(v[k]["clean"],v[k]["settled"]) for k in (F,R)],
              "minimum pools",dict(screen=3,repeat=4,dev=6)[stage],
              "provisional aggregate only",[k for k,m in gate[stage].items() if not any(m.values())])
    return current


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    inspect(args.root, args.full)
