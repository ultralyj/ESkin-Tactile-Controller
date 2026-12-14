"""3.3.2. Matched first-load, pre-loss, stable test of the learned selector.

Outputs the two independently fitted heads and fixed-action controls. Unlike
the simulation planner, the head only observes state and 20 prior samples.
"""
from collections import Counter
import gc
import random
import sys
from unittest.mock import patch

import torch
import numpy as np

from harbor.pointgoal.core import sha
from . import panel
from .evidence import HAZARDS, physical, read, save
from .hold import Hold
from .hold_data import features, source_features, VERSION
from .learn import HOLDOUT
from .night import Run
from .ranker import ARCHIVE, MODEL_FILES, restore, SEEDS
from .capacity import reserve, NCONSTRAINT

LABELS = ("F", "Frepeat", "fixed1", "fixed2", "first", "second", "rank_top1")
PANEL_SEEDS = {"policy01": 3390000, "policy02": 3490000, "policy03": 3590000,
               "policy04": 3690000}
STREAMS = (910001, 920001)


def load_models(folder, device, version=VERSION):
    fit = read(folder/"fit.json")
    if fit["version"] != version or fit["models"] != list(MODEL_FILES):
        raise ValueError("Incompatible fit")
    result = []
    for f, expected in zip(MODEL_FILES, SEEDS, strict=True):
        if sha(folder/f) != fit["results"][f]["sha"]:
            raise ValueError("Modified checkpoint")
        model, seed = restore(folder/f, device, version)
        if seed != expected or model.allowed.tolist() != fit["info"]["allowed"]:
            raise ValueError("Training seed or action mask changed")
        result.append(model)
    return result, fit


def split(rows, seed, remaining):
    """Stratify by baseline outcome but branch at the first support in all strata."""
    bag = list(rows)
    early = {r["source"]: r for r in rows if r["stage"] != "late"}
    if len(early) != sum(r["stage"] != "late" for r in rows):
        raise ValueError("Repeated initial support")
    random.Random(seed).shuffle(bag)
    selected = []
    used = set()
    for r in bag:
        stage = r["stage"]
        src = r["source"]
        if remaining.get(stage, 0) and src not in used and src in early:
            first = early[src]
            if stage == "late" and (first["age"] >= r["age"] or first["stage"] == "stable"):
                continue
            selected.append(dict(seed=seed, stage=stage, index=first["index"], source=src,
                                 age=first["age"], stratum_age=r["age"]))
            remaining[stage] -= 1
            used.add(r["source"])
    return selected


def prepare(run):
    seed0 = PANEL_SEEDS[run.name]
    dest = run.root/run.name
    dest.mkdir()
    run.archive(ARCHIVE + ["rank_check.py", "capacity.py"])
    remaining = HOLDOUT.copy()
    pools = {}
    for j in range(4):
        seed = seed0 + 100*j
        folder = dest/f"cases{j:02d}"
        run.status(stage="policy_pool", seed=seed, remaining=remaining, njmax=NCONSTRAINT)
        with reserve():
            panel.collect(folder, seed, run.check)
        rows = read(folder/"states.json")
        pools[folder.name] = split(rows, seed, remaining)
        gc.collect()
        torch.cuda.empty_cache()
        if not any(remaining.values()):
            break
    if any(remaining.values()):
        raise ValueError("Too few distinct policy cases")
    save(dest/"sample.json", dict(version=VERSION, split="policy", pools=pools,
                                  counts=HOLDOUT, test="sealed"))
    return "policy_sample_ready"


@torch.no_grad()
def choose(x, models, blocked):
    fixed = [k if k not in blocked else 0 for k in (1, 2)]
    baseline = torch.zeros(len(x), 2, device=x.device, dtype=torch.long)
    scores = models[0].rank(x)
    if not torch.isfinite(scores).all():
        raise ValueError("Nonfinite scores")
    return torch.cat((baseline, baseline.new_tensor(fixed).expand(len(x), -1),
                      models[0].select(x)[:, None], models[1].select(x)[:, None],
                      (scores.argmax(1)+1)[:, None]), 1)


def outcome(f, y, response):
    added = [k for k in HAZARDS if y[k] and not f[k]]
    actual = bool(y["arm_changed"] and y["changed"] and response and response["ok"])
    new = bool(y["clean_carry"] and not f["success"])
    return dict(clean=y["clean_carry"], hit=y["success"], dropped=y["dropped"], changed=actual,
                loss=f["clean_carry"] and not y["clean_carry"],
                hit_loss=f["success"] and not y["success"], added=added,
                gain=new and actual and not added, unconfirmed=new and not actual)


def summarize(rows, name):
    def ids(fn):
        return [[r["seed"], r["source"]] for r in rows if fn(r, r["scores"][name])]
    gain = ids(lambda r, y: y["gain"])
    loss = ids(lambda r, y: y["loss"])
    lost_hit = ids(lambda r, y: y["hit_loss"])
    added = ids(lambda r, y: y["added"])
    stable_loss = ids(lambda r, y: r["stage"] == "stable" and y["loss"])
    changes = ids(lambda r, y: y["changed"])
    unknown = ids(lambda r, y: y["unconfirmed"])
    total = len(gain)-len(loss)
    # Count all regressions, including those that might also occur between two runs of F.
    eligible = bool(total >= 4 and not (stable_loss or lost_hit or added or loss))
    return dict(n=len(rows), clean=len(ids(lambda r,y: y["clean"])), hits=len(ids(lambda r,y: y["hit"])),
                requests=sum(r["choices"][name] > 0 for r in rows), changes=len(changes),
                dropped=len(ids(lambda r, y: y["dropped"])), gained=gain, lost=loss, net=total,
                lost_hit=lost_hit, stable_lost=stable_loss, new_events=added, unconfirmed=unknown,
                no_action_losses=ids(lambda r, y: y["loss"] and not y["changed"]), eligible=eligible)


def analyze(reps, labels=LABELS):
    if len(reps) != 2:
        raise ValueError("Both independent surface streams required")
    report = []
    keys = []
    for rows in reps:
        ids = [(r["seed"], r["source"]) for r in rows]
        if (Counter(r["stage"] for r in rows) != HOLDOUT or len(ids) != len(set(ids))
                or (keys and ids != keys)):
            raise ValueError("Incorrect policy sample")
        keys = ids
        report.append({name: summarize(rows, name) for name in labels})
    shared = {}
    for tag in labels:
        a, b = (r[tag] for r in report)
        common = sorted([g for g in a["gained"] if g in b["gained"]])
        shared[tag] = dict(repeated=common, passed=a["eligible"] and b["eligible"] and len(common) >= 4)
    return dict(trials=report, common=shared, passed=all(shared[t]["passed"] for t in ("first", "second")))


def gather(path, scores, plan, picks, arm_q, labels=LABELS):
    with np.load(path.with_suffix(".npz")) as data:
        arrays = [data[k] for k in ("ctrl", "qpos", "branch_frame", "steps", "source")]
        shadow = data["delta"]
    rows = []
    for j, p in enumerate(picks):
        f = j*len(labels)
        base = scores[f]
        record = dict(**p, choices=dict(zip(labels, plan[j], strict=True)), scores={}, responses={})
        if base["changed"] or base["requested"]:
            raise ValueError("Baseline changed")
        for k, tag in enumerate(labels):
            y = scores[f+k]
            if y["source"] != p["source"] or y["age"] != p["age"]:
                raise ValueError("Replay does not match sample")
            response = None
            if y["arm_changed"]:
                if plan[j][k] == 0:
                    raise ValueError("Unrequested intervention")
                response = physical(*arrays, f, f+k, arm_q, shadow)
                record["responses"][tag] = response
            record["scores"][tag] = outcome(base, y, response)
        rows.append(record)
    return rows


@torch.inference_mode()
def check_policy(run, model_job, policy_pool):
    src = run.root/policy_pool
    dest = run.root/run.name
    dest.mkdir()
    run.archive(ARCHIVE + ["rank_check.py"])
    sample = read(src/"sample.json")
    models, fit = load_models(run.root/model_job, "cuda")
    if sample["split"] != "policy" or sample["counts"] != HOLDOUT:
        raise ValueError("Incorrect hold-out designation")
    blocked = set(fit["info"]["blocked"])
    if not {3, 4, 5} <= blocked:
        raise ValueError("Do not run the rejected fine-alignment controller")
    reps = [[], []]
    frozen = {}
    for folder, rows in sample["pools"].items():
        path = src/folder
        seed = read(path/"spec.json")["seed"]
        if (seed in fit["info"]["pools"] or seed not in [PANEL_SEEDS[policy_pool]+100*i for i in range(4)]
                or any(r["seed"] != seed for r in rows)):
            raise ValueError("Not an independent policy pool")
        starts = read(path/"states.json")
        for r in rows:
            first = starts[r["index"]]
            if (first["stage"] == "late" or first["source"] != r["source"] or
                    first["age"] != r["age"]):
                raise ValueError("Policy may only choose at the initial support")
        x = source_features(path)[[r["index"] for r in rows]].cuda()
        plans = choose(x, models, blocked)
        frozen[folder] = dict(rows=rows, plan=plans.tolist(),
                              ranking=(models[0].rank(x).argsort(1, descending=True)+1).tolist(),
                              scores=models[0].rank(x).tolist())
    save(dest/"frozen.json", dict(labels=LABELS, model_job=model_job, policy_pool=policy_pool,
                                  pools=frozen, streams=STREAMS, test="sealed"))
    for folder, plan_info in frozen.items():
        path = src/folder
        rows = plan_info["rows"]
        seed = rows[0]["seed"]
        x = source_features(path)[[r["index"] for r in rows]].cuda()
        for i in range(0, len(rows), 48):
            picks = rows[i:i+48]
            count = len(picks)
            ids = [p["index"] for p in picks for _ in LABELS]
            plan = plan_info["plan"][i:i+48]
            expected = torch.tensor(plan, device=x.device)
            replay = panel.Replay(path, len(ids))
            def select(c, obs, t):
                if t > 0:
                    return None
                actual = features(obs, c.history)[::len(LABELS)]
                torch.testing.assert_close(actual, x[i:i+count], rtol=1e-5, atol=2e-5)
                chosen = choose(actual, models, blocked)
                if not torch.equal(chosen, expected):
                    raise ValueError("Online policy decisions changed")
                return chosen.flatten()
            for rep, stream in enumerate(STREAMS):
                run.status(stage="policy_replay", pool=folder, start_row=i, count=count, repetition=rep)
                out = dest/f"{folder}-{i}-{rep}"
                replay.noise = None
                replay.noise = panel.clouds(replay.static["size"].to(x.device), seed + stream)
                with patch.object(panel, "Control32", Hold):
                    scores, _ = replay.play(ids, select, out, run.check)
                audit = gather(out, scores, plan, picks, replay.env.p.arm_q)
                save(out.with_name(out.name+"-audit.json"), audit)
                reps[rep].extend(audit)
            del replay
            gc.collect()
            torch.cuda.empty_cache()
    result = analyze(reps)
    for rep, rows in enumerate(reps):
        save(dest/f"results-{rep}.json", rows)
    save(dest/"result.json", dict(version=VERSION, model_job=model_job, pool=policy_pool, test="sealed", **result))
    return "policy_gate_passed" if result["passed"] else "policy_gate_failed"


if __name__ == "__main__":
    root, job, *args = sys.argv[1:]
    if job in PANEL_SEEDS and not args:
        Run(root, job, 4800).execute(prepare)
    else:
        Run(root, job, 3600).execute(check_policy, *args)
