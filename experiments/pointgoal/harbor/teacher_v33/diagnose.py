"""3.3.0. Read-only F and action diagnostics. No models or test data."""
from collections import Counter
from pathlib import Path
import json
import sys
import numpy as np


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def q(x):
    return np.round(np.quantile(x, [.1,.5,.9]), 4).tolist() if len(x) else []


def baseline(dest):
    rows = read(dest/"floor-0.json")
    with np.load(dest/"floor-0.npz") as data:
        error = data["error_m"]
        h = data["height_m"]
        impulses = data["armor_impulse_Ns"]
        act = data["applied_action_50hz"]
        all_flags = (data["chassis_hit_50hz"] | (data["wrist_end_N"]>0)
                     | data["dropped"] | data["tipped"])
        age = data["steps"]
        goal, start = data["goal"], data["start"]
        pose = data["box_pose_50hz"]
        rg = data["rotation"]
        actual = pose[..., 3:].reshape(*pose.shape[:2],3,3)
        delta = (actual*rg).sum(-2)
        # Diagonal elements can be sign flipped in pairs for box symmetry.
        trace = np.maximum(delta.sum(2), (2*delta.max(2)-delta.sum(2)))
        angle = np.degrees(np.arccos(((trace-1)*.5).clip(-1,1)))
        center = np.linalg.norm(pose[:,:,:3] - goal, axis=2)
    t = np.arange(len(h))[:,None]
    arms = impulses[:,:,:2]+impulses[:,:,2:4]
    dual = (arms[:,:,:,0]>2e-5).all(-1)
    support = (h>.05)&dual&(arms[:,:,:,1]>0).all(-1)&(t<age)
    onset = support.argmax(0)
    flags = (all_flags & (t<=onset)).any(0)
    dist = np.linalg.norm(goal[:,:2]-start[:,:2], axis=1)
    loss = np.array([r["loss"] if r["loss"] is not None else -1 for r in rows])
    drop = np.array([r["dropped"] for r in rows])
    good = np.array([r["clean_carry"] for r in rows])
    lifted = support.any(0)
    eras = np.array([r["min_error_m"] for r in rows])
    best = (error+(t>=age)*1000).argmin(0)
    out = dict(scenes=len(rows), support=int(lifted.sum()), preexisting=int((flags&lifted).sum()),
               hit=sum(r["success"] for r in rows), clean=int(good.sum()), drop=int(drop.sum()),
               wrist=sum(r["wrist"] for r in rows), chassis=sum(r["chassis"] for r in rows))
    for key, mask in (("clean_cases", good), ("recoverable_start", lifted&~flags&~good),
                      ("dropped_no_prior", lifted&~flags&drop)):
        ix = np.flatnonzero(mask)
        lost = mask & (loss>onset)
        at = best[ix],ix
        out[key] = dict(n=len(ix), distance_m=q(dist[ix]), first_s=q(.02*onset[ix]),
                        contact_loss=int(lost.sum()), loaded_to_loss_s=q(.02*(loss-onset)[lost]),
                        min_error_m=q(eras[ix]), closest_center_m=q(center[at]), angle_deg=q(angle[at]),
                        under_5cm=int((eras[ix]<.05).sum()), under_10cm=int((eras[ix]<.10).sum()),
                        near_before_loss=int((lost & (best<loss)).sum()))
        if key=="dropped_no_prior":
            for gap in (75, 30, 10):
                ii = np.flatnonzero(lost & (loss-onset>gap))
                z = loss[ii]-gap,ii
                out[key][f"before_{gap}"] = dict(n=len(ii), clearance_m=q(h[z]),
                    error_m=q(error[z]), center_m=q(center[z]), angle_deg=q(angle[z]),
                    speed=q(abs(act[z][:,12])*.35), yaw=q(abs(act[z][:,13])*.8),
                    normal_min_N=q(arms[z][:,:,0].min(-1)/.02),
                    vertical_min_N=q(arms[z][:,:,1].min(-1)/.02))
    return out


def actions(rows, blocked=()):
    out = {}
    if not rows:
        return out
    for idx in range(1, len(rows[0]["actions"])):
        scores = Counter()
        wins = set()
        for r in rows:
            a = r["actions"][idx]
            reps = a["repeats"]
            if a["repeated"]:
                wins.add(r["source"])
                scores["wins_"+r["stage"]] += 1
            scores["tested"] += all(b["changed"]>0 for b in reps)
            scores["one_only"] += sum(bool(b["win"]) for b in reps)==1
            scores["stable_loss"] += r["stage"]=="stable" and any(b["lost"] for b in reps)
            scores["any_loss"] += any(b["lost"] for b in reps)
            scores["hazards"] += any(set(b["added"]) & {"wrist","chassis","tipped"} for b in reps)
            scores["delayed"] += all(b["delay"] is not None and b["delay"]>=25 for b in reps)
        out[idx] = dict(scores, rescues=len(wins), blocked=idx in blocked)
    return out


def snapshot(root):
    st = read(root/"status.json")
    summary = {k:st.get(k) for k in ("stage","job","local","result","error")}
    for folder in sorted(root.iterdir()):
        if not folder.is_dir() or not (folder/"spec.json").is_file():
            continue
        a = {}
        for p in sorted(folder.glob("floor-*.json")):
            data = read(p)
            a[p.stem] = [sum(r[k] for r in data) for k in ("grasp_lifted","clean_carry","dropped","tipped")]
        if (folder/"collected.json").exists():
            a["groups"] = read(folder/"collected.json")["groups"]
        if (folder/"search-progress.json").exists():
            progress = read(folder/"search-progress.json")
            a["stat"] = [progress["states"],len(progress["positive_sources"]),progress["blocked"]]
            a["actions"] = actions(read(folder/"pairs.json"),progress["blocked"])
        summary[folder.name] = a
    return summary


if __name__ == "__main__":
    fn = baseline if "baseline" in sys.argv else snapshot
    print(json.dumps(fn(Path(sys.argv[1])), ensure_ascii=False))
