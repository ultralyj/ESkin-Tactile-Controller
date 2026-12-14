"""3.3.2. Retrospective retrieval on completed simulation branches.

This never grants a training or deployment pass. It estimates whether ranking
can reduce the width of future searches, on a shared set of stored outcomes.
"""
from pathlib import Path
import sys

import torch

from .evidence import read, save
from .hold_data import source_features, VERSION
from .motion_gate import manifest, PRIORITY
from .rank_check import load_models


def measure(order, labels, records, blocked):
    """One label per scene even if several alternatives worked."""
    if not len(order) == len(labels) == len(records):
        raise ValueError("Missing scores or labels")
    good, second, total = [], [], []
    harm, requests, changed = set(), 0, 0
    successes = [0, 0]
    for options, label, row in zip(order, labels, records, strict=True):
        if (label["index"] != row["index"] or label["source"] != row["source"]
                or len(options) != len(set(options)) or not set(options) <= set(range(1, 6))-blocked):
            raise ValueError("Misaligned or invalid queries")
        key = row["source"]
        valid = set(label["valid"])
        if valid:
            total.append(key)
            if valid.intersection(options[:1]):
                good.append(key)
            if valid.intersection(options[:2]):
                second.append(key)
        selected = row["actions"][options[0] if options else 0]["repeats"]
        requests += bool(options)
        changed += int(all(r["changed"] for r in selected))
        for rep, r in enumerate(selected):
            successes[rep] += bool(r["clean"])
            if r["lost"] or r["added"]:
                harm.add(key)
    if len(total) != len(set(total)):
        raise ValueError("Duplicate source")
    return dict(n=len(order), references=len(total), robust_top1=len(good), robust_top2=len(second),
                first_choice_requests=requests, first_choice_active_twice=changed,
                first_choice_clean=successes, first_choice_any_harm=len(harm),
                missed_top2=sorted(set(total)-set(second)))


@torch.inference_mode()
def evaluate(root, model_job, study_job, destination):
    models, fit = load_models(root/model_job, "cpu")
    design = read(root/study_job/"design.json")
    if design["seed"] in fit["info"]["pools"]:
        raise ValueError("Ranking diagnostic must use other scenes")
    blocked = set(fit["info"]["blocked"])
    if set(read(root/study_job/"summary.json")["blocked"])-blocked:
        raise ValueError("Independent comparison encountered a new tip")
    records = read(root/study_job/"pairs.json")
    labels = manifest(root, study_job, blocked, True)
    x = source_features(root/design["pool"])[design["indices"]]
    reference = [j for j in PRIORITY if j not in blocked]
    orders = dict(F=[[] for _ in labels], fixed=[reference for _ in labels])
    for name, net in zip(("first", "second"), models, strict=True):
        allowed = sum(net.allowed.tolist())
        ranking = (net.rank(x).argsort(1, descending=True)[:, :allowed]+1).tolist()
        orders[name] = ranking
        orders[name+"_direct"] = [[a] if a else [] for a in net.select(x).tolist()]
    results = {tag:measure(seq, labels, records, blocked) for tag, seq in orders.items()}
    dest = root/destination
    dest.mkdir()
    save(dest/"queries.json", orders)
    save(dest/"result.json", dict(version=VERSION, evaluation="retrospective_only",
                                 model=model_job, pool=design["pool"], branch=study_job,
                                 test="sealed", updates=0, results=results))
    return results


if __name__ == "__main__":
    root, model, study, dest = sys.argv[1:]
    torch.set_num_threads(2)
    report = evaluate(Path(root), model, study, dest)
    for name, info in report.items():
        print(name, {k:v for k, v in info.items() if not isinstance(v, list)})
