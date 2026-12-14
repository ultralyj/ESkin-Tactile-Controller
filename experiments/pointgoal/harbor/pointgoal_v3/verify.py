"""v3.0.1. Recheck the actual PPO logs, snapshots and closed-loop scores on CPU."""
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

from harbor.pointgoal.core import load, read, sha, write_json, ROOT
from harbor.teacher22.edge_ppo import digest
from .panel import check, summarize, PARENT
from .train import eligible, METRICS


def sources(root):
    base = Path(__file__).resolve().parent
    folders = [base, ROOT/"harbor/teacher22", ROOT/"harbor/pointgoal",
               ROOT/"harbor/phase1", ROOT/"tacdex"]
    paths = [p for folder in folders for p in folder.glob("*.py")]
    paths += [base/"RUN.md", ROOT/"requirements.lock", ROOT/"assets/robot_tactile.xml",
              ROOT/"assets/scene_tactile.xml"]
    records = {}
    for path in paths:
        rel = path.relative_to(ROOT)
        target = root / "source" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copyfile(path, target)
        assert sha(target) == sha(path), rel
        records[rel.as_posix()] = sha(target)
    spec = read(root/"p1/spec.json")
    assert sha(base/"probe.py") == spec["source_hash"]
    assert sha(base/"bank.py") == spec["bank_hash"]
    write_json(root/"sources.json", records)


def validate(root):
    m = read(root/"p2-spec.json")
    panel = root/"panel"
    all_scores = {}
    paths, training, schedules = {}, {}, {}
    comparison = {}
    for tag in ["F", "Frepeat"] + [a+str(m["rounds"]) for a in m["arms"]]:
        rows = read(panel/(tag+".json"))
        audit = read(panel/(tag+"-audit.json"))
        path = panel/(tag+".npz")
        assert sha(path) == audit["replay_sha"]
        stages = ["loaded"] if tag.startswith("F") else m["stages"]
        replay = check(path, panel/"F.npz", rows, tag[0], stages)
        summary = summarize(rows)
        assert all(audit[k] == v for k,v in {**replay, **summary}.items())
        with np.load(path) as d:
            valid = np.arange(len(d["delta"]))[:, None] < d["steps"]
            gate = d["gate_open"].astype(bool)
            changed = d["delta"] > 1e-6
            assert not (valid & ~gate & changed).any()
            off = d["offset"][valid & gate]
            summary.update(dual_changes=int((valid & changed).sum()),
                           abs_mm=float(np.mean(np.abs(off[:,0]))*10),
                           abs_mrad=float(np.mean(np.abs(off[:,1]))*50))
        all_scores[tag] = summary
        if tag.startswith("F"):
            continue
        arm = tag[0]
        lines = [json.loads(x) for x in (panel/(arm+".jsonl")).read_text().splitlines()]
        assert [x["step"] for x in lines] == list(range(1, m["rounds"]+1))
        assert max(x["guard"] for x in lines) <= 1e-6
        assert max(x["replay_error"] for x in lines) <= 1e-4
        init = read(panel/(arm+"-initial.json"))
        for step in range(48, m["rounds"]+1, 48):
            p = panel/f"{arm}{step}.pt"
            ck = load(p)
            paths[p.name] = sha(p)
            assert ck["parent"] == PARENT and ck["step"] == step and ck["arm"] == arm
            assert ck["initial"] == init
            for part in ("policy","critic"):
                assert all(torch.isfinite(v).all() for v in ck[part].values())
            assert ck["actor_steps"] == lines[step-1]["actor_steps"]
            assert ck["critic_steps"] == step*9
            assert ck["totals"] == {k:sum(x[k] for x in lines[:step]) for k in METRICS}
        assert digest(ck["policy"].values()) != init["actor"]
        for k, h in ck["scene_hashes"].items():
            assert comparison.setdefault(k, h) == h
        if "loaded" not in stages:
            assert not sum(x["loaded_air"] for x in lines)
        assert sum(x["fresh_frames"] for x in lines[-12:]) == 12*m["n"]*m["horizon"]
        result = read(panel/(arm+"-result.json"))
        assert result["decision"] == eligible(all_scores["F"], summary)
        assert result["seconds"] <= 1800
        training[arm] = dict(actor=ck["actor_steps"], critic=ck["critic_steps"],
                             seconds=result["seconds"], **ck["totals"])
        if (panel/f"{arm}-starts.pt").exists():
            history = load(panel/f"{arm}-starts.pt")
            mixed = history[history[:,2] != 0]
            schedules[arm] = sorted(mixed.tolist())
            training[arm]["sources"] = len(mixed[:,3].unique())
    if schedules:
        assert all(r == next(iter(schedules.values())) for r in schedules.values())
    eligible_arms = [a for a in m["arms"] if eligible(all_scores["F"],
                     all_scores[a+str(m["rounds"])])["passed"]]
    assert read(root/"p2-finished.json")["eligible"] == eligible_arms
    result = dict(version="3.0.1", training=training, scores=all_scores,
                  eligible=eligible_arms, checkpoints=paths, checks="passed")
    write_json(root/"verified.json", result)
    print(result)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    sources(folder)
    if "--archive-only" not in sys.argv:
        validate(folder)
