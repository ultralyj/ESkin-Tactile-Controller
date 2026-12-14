"""v1.0. CPU kinematic reconstruction from v3 floor starts. No simulation advance."""
import csv
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from tacdex.model import ARMS, build_model
from tacdex.feedback import forearm_shell_points

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
DATA = OUT.parent/"runs/pointgoal-v3-local01/p1"
CK = ROOT.parent/"eskin-l40-v1/runs/round3-ab-25545/A/train/checkpoints/iter_0000035.pt"


def first(a, n=1):
    if len(a) < n:
        return None
    x = np.flatnonzero(np.convolve(a, np.ones(n), "valid") == n)
    return int(x[0]) if len(x) else None


def main():
    cfg = torch.load(CK, weights_only=True, map_location="cpu")["config"]["env"]
    model, _ = build_model()
    arm = [model.joint(k).qposadr[0] for k in ARMS]
    data = mujoco.MjData(model)
    links = [model.body(side+"_link4").id for side in ("l", "r")]
    pad = forearm_shell_points(model, torch.tensor([cfg["armor_profile"][0]]))[0].numpy()
    rows = []
    for rep in (0, 1):
        base = DATA / f"floor-0-{rep}"
        with np.load(base.with_suffix(".npz")) as d:
            frames = {k:d[k] for k in ("steps", "qpos", "box_pose_50hz", "armor_impulse_Ns",
                      "height_m", "prior_load", "dropped", "applied_action_50hz", "targets",
                      "ctrl", "goal", "size", "early")}
        scores = json.loads(base.with_suffix(".json").read_text())
        for i, score in enumerate(scores):
            n = int(frames["steps"][i])
            a = frames["armor_impulse_Ns"][:n, i]
            arms = a[:, :2]+a[:, 2:4]
            dual = (arms[:, :, 0] > 2e-5).all(1)
            on = dual & (arms[:, :, 1] > 0).all(1) & (frames["height_m"][:n, i] > .05)
            assert np.array_equal(on[:-1], frames["prior_load"][1:n, i])
            t = first(on)
            row = dict(rep=rep, case=i, dual=bool(dual.any()), loaded=t is not None,
                       drop=score["dropped"], clean=score["clean_carry"], hit=score["success"])
            rows.append(row)
            if t is None:
                continue
            loss = first(~dual[t:],5)
            drop = first(frames["dropped"][:n, i])
            stop = min(t+loss if loss is not None else n, drop if drop is not None else n)
            row.update(lift_s=t/50, loss_s=loss/50 if loss is not None else None,
                       drop_s=(drop-t)/50 if drop is not None else None)
            if stop <= t:
                continue
            q = frames["qpos"][t:stop,i]
            box = frames["box_pose_50hz"][t:stop,i]
            rot = box[:,3:].reshape(-1,3,3)
            pts = np.empty((len(q),2,3))
            for j, state in enumerate(q):
                data.qpos[:] = state
                mujoco.mj_kinematics(model, data)
                pts[j] = data.xpos[links] + (data.xmat[links].reshape(2,3,3) @ pad[...,None])[...,0]
            local = (pts-box[:,None,:3]) @ rot
            z = local[:,:,2].mean(1)
            drift = (z-z[0])*1000
            span = np.linalg.norm(pts[:,1]-pts[:,0],axis=1)
            skew = local[:,0,2]-local[:,1,2]
            drive = frames["applied_action_50hz"][t:stop,i,12:]
            move = first((np.abs(drive)>.05).any(1),5)
            slip = first(drift>20,5)
            turn = np.abs(drive[:,1])
            pitch = np.rad2deg(np.arccos(np.clip(rot[:,2,2],-1,1)))
            target = frames["targets"][t:stop,i]
            ctrl = frames["ctrl"][t:stop,i,2:]
            tracking = np.abs(ctrl-q[:,arm])
            slew = np.abs(target-ctrl)
            force = arms[t:stop,:,0]/.02
            h = frames["height_m"][t:stop,i]
            row.update(usable_s=len(q)/50, prior_loaded_fraction=float(on[t:stop].mean()),
                       moved_at_s=move/50 if move is not None else None,
                       drift20_s=slip/50 if slip is not None else None,
                       moved_before_drift=move is not None and slip is not None and move<slip,
                       drift20=slip is not None,
                       last_xy_gap_m=float(np.linalg.norm(box[-1,:2]-frames["goal"][i,:2])),
                       turn_last_s=float(turn[-50:].mean()),
                       at_start_top_margin_mm=float((frames["size"][i,2]/2-z[0])*1000),
                       at_end_top_margin_mm=float((frames["size"][i,2]/2-z[-1])*1000),
                       peak_tilt_deg=float(pitch.max()), last_height_m=float(h[-1]),
                       max_drift_mm=float(drift.max()))
            if len(q) < 20:
                continue
            for k, v in dict(z_mm=z*1000, span_mm=span*1000, skew_mm=np.abs(skew)*1000,
                            tilt_deg=pitch, tracking_rad=tracking.max(1), slew_rad=slew.max(1),
                            normal_N=force.mean(1), weak_N=force.min(1),
                            pad_h_mm=pts[:,:,2].mean(1)*1000, box_h_mm=box[:,2]*1000).items():
                row[k+"_start"] = float(v[:10].mean())
                row[k+"_end"] = float(v[-10:].mean())
                row[k+"_diff"] = row[k+"_end"]-row[k+"_start"]
    with (OUT/"events.csv").open("w", encoding="utf-8", newline="") as f:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    for rep in (0,1):
        group = [r for r in rows if r["rep"]==rep]
        print(rep, {k:sum(r[k] for r in group) for k in ("dual","loaded","drop","clean")})
        for kind in ("drop","clean"):
            selected = [r for r in group if r[kind] and r["loaded"]]
            print(kind,len(selected), "loss",sum(r["loss_s"] is not None for r in selected),
                  "confirmed drift",sum(bool(r.get("drift20")) for r in selected),
                  "move first",sum(bool(r.get("moved_before_drift")) for r in selected))
            valid = [r for r in selected if "z_mm_diff" in r]
            if valid:
                print("window pairs",len(valid), {k:round(float(np.median([r[k] for r in valid if r[k]!=None])),4)
                     for k in valid[0] if k.endswith("_diff") or k in ("usable_s","last_xy_gap_m",
                     "turn_last_s","prior_loaded_fraction","at_start_top_margin_mm","at_end_top_margin_mm")})


if __name__ == "__main__":
    main()
