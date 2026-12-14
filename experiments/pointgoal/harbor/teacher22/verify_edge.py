"""Read-only audit of v2.2.5 checkpoint lineage, gates and paired outcomes."""
import json
import csv
from pathlib import Path
import sys

import numpy as np
import torch

from harbor.pointgoal.core import load, read, sha, write_json
from .edge_control import OLD_DIM, Residual, WEIGHTS
from .edge_ppo import digest


def verify_training(root, key, spec):
    initial = read(root / (key+"-start.json"))
    seed, mode = key.split("-")
    assert initial["parent"] == WEIGHTS[seed]
    torch.manual_seed(initial["seed"])
    policy = Residual()
    assert initial["policy"] == digest(policy.state_dict().values())
    initial_w = policy.mean[0].weight.detach().clone()
    rows = [json.loads(line) for line in (root/(key+".jsonl")).read_text().splitlines()]
    assert len(rows) in spec["stages"]
    skipped = 0
    hashes = {}
    for i, row in enumerate(rows, 1):
        skipped += row["skipped"]
        assert row["step"] == i and row["critic_steps"] == 9*i
        assert row["actor_steps"] == 9*i-skipped
        assert row["max_error"] <= 1e-6 and row["changed"] <= row["open"]
        assert row["valid_air"] <= row["air"] <= row["open"] <= spec["n"]*spec["horizon"]
        assert row["unsaturated_air"] <= row["air"] - row["saturated_air"]
        assert row["replay_error"] <= 1e-4
        if i % 12:
            continue
        tag = key+str(i)
        path = root/(tag+".pt")
        ck = load(path)
        assert ck["tag"] == tag and ck["initial"] == initial
        assert ck["step"] == i and ck["actor_steps"] == row["actor_steps"]
        assert ck["critic_steps"] == row["critic_steps"] and ck["stats"]["skipped"] == skipped
        for field, count in (("air_steps","air"), ("opened","open"), ("unsaturated_air","unsaturated_air")):
            assert ck["stats"][field] == sum(r[count] for r in rows[:i])
        policy.load_state_dict(ck["policy"])
        assert all(torch.isfinite(t).all() for t in policy.parameters())
        hashes[tag] = sha(path)
    drift = (policy.mean[0].weight.detach() - initial_w)[:, OLD_DIM:].abs().max().item()
    if mode == "R":
        assert drift == 0
    assert policy.mean[-1].weight.abs().max().item() > 0
    stats = dict(ck["stats"], peak_used_mib=max(r["gpu_used_mib"] for r in rows),
                 peak_torch_mib=max(r["torch_peak_mib"] for r in rows),
                 max_replay_error=max(r["replay_error"] for r in rows),
                 valid_air=sum(r["valid_air"] for r in rows),
                 policy_edge_weights_max_change=drift, checkpoints=hashes)
    return stats, ck["scene_hashes"]


def verify_controls(path):
    with np.load(path) as d:
        active = np.arange(len(d["offset"]))[:, None] < d["steps"][None, :]
        gate = d["prior_load"]
        state = d["offset"]
        ref = d["feedback"]
        actual = d["applied_action_50hz"]
        np.testing.assert_array_equal(ref[active & ~gate], actual[active & ~gate])
        np.testing.assert_array_equal(ref[active, 12:], actual[active, 12:])
        assert np.max(np.abs(state[active & ~gate])) == 0.
        assert np.max(np.abs(state[active])) <= 1.000001
        slew = np.abs(np.diff(state, axis=0, prepend=np.zeros_like(state[:1])))
        assert (slew[active & gate] <= [.100001, .080001]).all()
        assert np.max(d["guard_error"][active]) <= 1e-6
        # A change of face, initial sample or loss invalidates the derivative.
        face = d["edge_face"]
        prev = np.concatenate((np.zeros_like(face[:1]), face[:-1]))
        rate_ok = (face == prev) & (face > 0)
        edge = d["edge"]
        np.testing.assert_array_equal(edge[active, 4:6], face[active] > 0)
        np.testing.assert_array_equal(edge[active, 6:8], rate_ok[active])
        expected = -np.diff(edge[:, :, :2], axis=0, prepend=np.zeros_like(edge[:1, :, :2]))/.02
        np.testing.assert_allclose(edge[active, 2:4], np.where(rate_ok, expected, 0.)[active], atol=1e-5)
        air = active & gate & (d["task"] == "Air")
        return dict(closed=int((active & ~gate).sum()), open=int((active & gate).sum()),
                    air_open=int(air.sum()), air_changed=int((air & (d["delta"] > 1e-6)).sum()),
                    median_abs_air_offset=(np.median(np.abs(state[air]), axis=0)*[10., 50.]).tolist()
                    if air.any() else None, offset_units=["mm", "mrad"])


def late_control(path, cases):
    """Match control input t to post-step sensors t-1; avoid padded observations."""
    with np.load(path) as data:
        edge, state, gate, change = (data[k] for k in ("edge", "offset", "prior_load", "delta"))
        for row in cases:
            if row["tag"] != path.stem or row["task"] != "Air" or row["drop"] != "1" or not row["loss_s"]:
                continue
            i = int(row["case"])
            start = int(row["lift_step"])-1
            end = start + round(float(row["loss_s"])*50)
            if end-start < 50:
                continue
            sl = slice(end-50, end)
            # Last 50 measurements immediately before loss. The final one
            # determines the action applied at the first frame of the break.
            valid = edge[sl, i, 4:6].astype(bool).all(1)
            risk = valid & (edge[sl, i, :2].min(1) < .01)
            action = slice(end-49, end+1)
            active = gate[action, i]
            moving = change[action, i] > 1e-6
            cmd = state[action, i][active]
            yield dict(tag=path.stem, case=i, seconds_to_break=end/50-start/50,
                       valid=int(valid.sum()), near_cm=int(risk.sum()), open=int(active.sum()),
                       open_near_cm=int((active & risk).sum()), changed=int(moving.sum()),
                       abs_mm=float(np.abs(cmd[:, 0]).mean()*10) if len(cmd) else None,
                       abs_mrad=float(np.abs(cmd[:, 1]).mean()*50) if len(cmd) else None)


def verify(root):
    spec = read(root/"spec.json")
    assert spec["weights"] == WEIGHTS
    for path, value in spec["sources"].items():
        assert sha(root/"source"/path) == value, path
    runs, banks = {}, {}
    for key in spec["order"]:
        if (root/(key+".jsonl")).is_file():
            runs[key], banks[key] = verify_training(root, key, spec)
    for parent in {s[:3] for s in runs}:
        a, b = (parent+"-"+m for m in "RE")
        assert read(root/(a+"-start.json")) == read(root/(b+"-start.json"))
        assert all(banks[a][k] == banks[b][k] for k in banks[a].keys() & banks[b].keys())
    replays = {p.stem: verify_controls(p) for p in sorted(root.glob("*.npz"))}
    with (root/"edge_cases.csv").open(encoding="utf8") as f:
        cases = list(csv.DictReader(f))
    late = [row for tag in replays for row in late_control(root/(tag+".npz"), cases)]
    if late:
        with (root/"late_control.csv").open("w", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, fieldnames=list(late[0]))
            writer.writeheader()
            writer.writerows(late)
    result = dict(training=runs, replays=replays, totals={
        field:sum(t[field] for t in runs.values())
        for field in ("rounds","env_steps","opened","air_steps","actor_steps","critic_steps","skipped","seconds")})
    write_json(root/"verified.json", result)
    return result


if __name__ == "__main__":
    print(verify(Path(sys.argv[1]))["totals"])
