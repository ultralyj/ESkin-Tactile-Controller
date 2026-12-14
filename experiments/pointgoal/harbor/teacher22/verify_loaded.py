"""v2.2.3. Reconstruct the trigger independently from post-step replay impulses."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from .verify_authority import PAIRED, check_effect, check_replay, check_training, read, weights


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_gate(data, effect, mode):
    valid = effect["valid"]
    loads = data["armor_impulse_Ns"]
    arms = loads[:, :, :2] + loads[:, :, 2:4]
    post = ((arms[..., 0] > 2e-5).all(2) & (arms[..., 1] > 0).all(2)
            & (data["height_m"] > .05) & valid)
    prior = np.zeros_like(post)
    prior[1:] = post[:-1]
    gate = prior & (mode == "G")
    np.testing.assert_array_equal(effect["supported"][valid], prior[valid])
    np.testing.assert_array_equal(effect["gate"][valid], gate[valid])
    live, base, head = (effect[name] for name in ("live", "feedback", "head"))
    for field in (base, head):
        np.testing.assert_array_equal(live[valid & ~gate], field[valid & ~gate])
    np.testing.assert_array_equal(live-base, effect["diff"])
    np.testing.assert_array_equal(live-head, effect["route"])
    # Independently derive final wheel rates from the action applied by PointEnv.
    from tacdex.model import RADIUS, TRACK
    speed, turn = (data["applied_action_50hz"][:, :, i] for i in (12, 13))
    v, w = .35*speed, .8*turn
    wheels = np.stack(((v+w*TRACK/2)/RADIUS, -(v-w*TRACK/2)/RADIUS), 2)
    wheels /= np.maximum(1., abs(wheels).max(2, keepdims=True)/10)
    np.testing.assert_allclose(live[valid], wheels[valid], rtol=0, atol=2e-6)
    return prior & valid, post


def analyze(root, tag, entry, ref):
    mode = tag.split("-")[1]
    rows = read(root/(tag+".json"))
    with np.load(root/(tag+".npz")) as d, np.load(root/(tag+"-effect.npz")) as e:
        for name, value in ref.items():
            np.testing.assert_array_equal(d[name], value, err_msg=name)
        _, after, steps = check_replay(d, rows, entry)
        check_effect(e, steps, entry, tag)
        prior, post = check_gate(d, e, mode)
        gate = e["gate"] & e["valid"]
        peak = np.abs(e["diff"]).max(2)
        planner = np.abs(e["route"]).max(2)
        head = np.abs(e["head"] - e["feedback"]).max(2)
        carry, drops = e["carry"], d["dropped"]
        signals = {name: e[name] for name in ("slip_z_m_s", "tracking_rad", "speed_m_s")}
        out = []
        for i, row in enumerate(rows):
            up = np.flatnonzero(post[:, i])
            mask = prior[:, i]
            window = slice(0, 0)
            if len(up):
                # Up to five supported decision frames ending with the first
                # transition out of support. A terminal truncation is not a loss.
                loss = np.flatnonzero(mask & ~post[:, i])
                if len(loss):
                    end = loss[0]+1
                    window = slice(max(up[0]+1, end-5), end)
            metrics = {name: float(x[window, i].mean()) if window.stop else None
                       for name, x in signals.items()}
            down = np.flatnonzero(drops[:steps[i], i])
            out.append(dict(group=tag, case=i, task=row["task"], steps=int(steps[i]),
                            hit=int(row["success"]), clean=int(row["clean_carry"]),
                            near=int(row["success_5cm"]), best_cm=row["min_error_m"]*100,
                            grasp=int(bool(len(up))), fall_after=int(after[i]),
                            chassis=int(row["chassis"]), wrist=int(row["wrist"]),
                            first_grasp_step=int(up[0]+1) if len(up) else None,
                            first_drop_step=int(down[0]+1) if len(down) else None,
                            loaded=int(mask.sum()), opened=int(gate[:, i].sum()),
                            loaded_carry=int((mask & carry[:, i]).sum()),
                            changed=int((peak[mask, i] > 1e-5).sum()),
                            planner=int((planner[mask, i] > 1e-5).sum()),
                            head=int((head[mask, i] > 1e-5).sum()),
                            large=int((peak[mask, i] > .1).sum()),
                            sum_peak=float(peak[mask, i].sum(dtype=float)), **metrics))
        return out


def aggregate(rows):
    total = {key: sum(row[key] for row in rows) for key in
             ("steps", "hit", "near", "grasp", "fall_after", "clean", "wrist", "chassis",
              "loaded", "opened", "loaded_carry", "changed", "planner", "head", "large")}
    total.update(n=len(rows), changed_cases=sum(row["changed"] > 0 for row in rows),
                 mean_cm=np.mean([row["best_cm"] for row in rows]).item(),
                 mean_peak=sum(row["sum_peak"] for row in rows)/max(total["loaded"], 1))
    losses = [r for r in rows if r["slip_z_m_s"] is not None]
    total["losses"] = len(losses)
    for key in ("slip_z_m_s", "tracking_rad", "speed_m_s"):
        total[key] = float(np.median([r[key] for r in losses])) if losses else None
    return total


def paired(g, other):
    rng = np.random.default_rng(223)
    result = {}
    for metric in ("hit", "clean", "grasp", "fall_after", "best_cm"):
        delta = np.array([a[metric]-b[metric] for a, b in zip(g, other)]).reshape(2, 96)
        grouped = delta.mean(0).reshape(32, 3)
        if metric == "clean":
            grouped = grouped[:, 1:2]
        draws = np.stack([x[rng.integers(0, 32, (10000, 32))].mean(1)
                          for x in grouped.T]).mean(0)
        result[metric] = [float(grouped.mean()), *np.percentile(draws, [2.5, 97.5]).tolist()]
    return result


def compare_prefix(root, seed):
    """Report solver divergence separately from same-state actuator checks."""
    with np.load(root/f"{seed}-G.npz") as g, np.load(root/f"{seed}-off.npz") as off, \
            np.load(root/f"{seed}-G-effect.npz") as ge, np.load(root/f"{seed}-off-effect.npz") as oe:
        length = min(len(ge["valid"]), len(oe["valid"]))
        valid = ge["valid"][:length] & oe["valid"][:length]
        loaded = ge["supported"][:length] | oe["supported"][:length]
        prefix = valid & ~np.maximum.accumulate(loaded, axis=0)
        result = dict(common_frames=int(prefix.sum()))
        for field in ("qpos", "applied_action_50hz"):
            delta = np.abs(g[field][:length]-off[field][:length]).max(2)
            result[field] = dict(exact_cases=int((~prefix | (delta == 0)).all(0).sum()),
                                 first_frame_max_abs=float(delta[0].max()),
                                 within_1e5=int((~prefix | (delta <= 1e-5)).all(0).sum()),
                                 median_case_max=float(np.median(np.where(prefix, delta, 0).max(0))),
                                 max_abs=float(delta[prefix].max()))
        return result


def audit(root):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    spec, report = read(root/"spec.json"), read(root/"summary.json")
    assert spec["version"] == "2.2.3" and spec["seeds"] == [303, 404] and spec["modes"] == ["F", "G"]
    assert (spec["cases"], spec["n"], spec["horizon"], spec["updates"]) == (96, 64, 24, 48)
    assert spec["dev"] == 221217 and "4060" in spec["device"]
    src = Path(__file__).parent
    for name, digest in spec["sources"].items():
        assert sha(src/name) == digest
    parent = weights(root/"parent.pt")
    prev = root.parent/"teacher22-authority01"
    old = weights(prev/"parent.pt")
    assert parent.keys() == old.keys() and all(torch.equal(v, old[k]) for k, v in parent.items())
    with np.load(prev/"T0.npz") as baseline:
        ref = {k: baseline[k] for k in PAIRED}
    groups, train = {}, {}
    modes = ("F", "G", "off")
    assert set(report) == {f"{seed}-{m}" for seed in spec["seeds"] for m in modes}
    for seed in spec["seeds"]:
        start = np.load(root/f"{seed}-F-start.npy")
        np.testing.assert_array_equal(start, np.load(root/f"{seed}-G-start.npy"))
        np.testing.assert_array_equal(start, np.load(prev/f"{seed}-A-start.npy"))
        for mode in modes:
            tag = f"{seed}-{mode}"
            entry = report[tag]
            assert entry["evaluator"] == sha(src/"loaded_eval.py")
            assert entry["scoring"] == sha(src.parent/"pointgoal/evaluation.py")
            assert entry["condition"] == ("G" if mode == "G" else "F")
            assert entry["checkpoint"] == sha(root/f"{seed}-{'F' if mode == 'F' else 'G'}.pt")
            if mode != "off":
                count = check_training(root, tag, spec, parent)
                assert read(root/(tag+"-config.json"))["ppo"] == read(root/"303-F-config.json")["ppo"]
                log = [json.loads(line) for line in (root/(tag+".jsonl")).read_text().splitlines()]
                assert all(r["leaks"] == 0 and r["opened"] == (r["supported"] if mode == "G" else 0)
                           for r in log)
                state = weights(root/(tag+".pt"))
                drive = sum(int((state[k] != parent[k]).sum()) for k in ("drive.bias", "drive.weight"))
                if mode == "F":
                    assert count == drive == 0
                train[tag] = dict(updates=len(log), seconds=log[-1]["time_s"], planner=count, drive=drive,
                                  opened=log[-1]["opened"], supported=log[-1]["supported"])
            groups[tag] = analyze(root, tag, entry, ref)
            print(tag, "hits", [r["case"] for r in groups[tag] if r["hit"]],
                  "clean", [r["case"] for r in groups[tag] if r["clean"]])
    with (root/"stages.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(groups["303-G"][0]))
        writer.writeheader()
        for rows in groups.values():
            writer.writerows(rows)
    for mode in modes:
        groups[mode] = groups["303-"+mode] + groups["404-"+mode]
    stats = {key: {task: aggregate([r for r in rows if task == "all" or r["task"] == task])
                   for task in ("all", "Air", "Lift", "Ground")} for key, rows in groups.items()}
    for mode in modes:
        print(mode, stats[mode]["all"], stats[mode]["Air"])
    stats["training"] = train
    stats["prefix"] = {str(s): compare_prefix(root, s) for s in spec["seeds"]}
    for label in ("F", "off"):
        stats["G-"+label] = paired(groups["G"], groups[label])
    (root/"stages.json").write_text(json.dumps(stats, indent=2, allow_nan=False), encoding="utf8")
    print("Audit passed", train)


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
