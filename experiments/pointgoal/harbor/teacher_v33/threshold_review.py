"""3.3.10-D1. Descriptive 2x2 attribution, using both historical cutoffs. No threshold tuning."""
from pathlib import Path
import sys
from unittest.mock import patch

import torch

from harbor.pointgoal.core import sha
from . import bounded_rank, fit_more, fork_air, more_check, ranker
from .evidence import read, save
from .learn import load

CUTS = (.30,.40)
LABELS = ("old1","old2","base1","base2")


def summarize(records):
    result = {}
    for k in records[0]["outcomes"]:
        series = [p["outcomes"][k] for p in records]
        result[k] = {metric:sum(len(a[metric]) if isinstance(a[metric], list) else a[metric]
               for a in series) for metric in ("actual","selected","success","clean_carry","gain",
               "any_hit_loss","net","any_clean_loss","any_new_events","dropped")}
    return result


@torch.inference_mode()
def run(root):
    output = root/"threshold06.json"
    if output.exists():
        raise ValueError("Already recorded")
    control = root/"compare06-3.json"
    doc = read(control)
    if doc["test"]!="sealed" or [r["job"] for r in doc["records"]]!=list(more_check.SOURCES):
        raise ValueError("Missing independent audit")
    old,a = bounded_rank.models(root/"fit04","cpu")
    base,b = fit_more.models(root/"fit06","cpu")
    if b["selected"]!="base":
        raise ValueError("Original 8-D model comparison only")
    models = old+base
    paths = [(root/"fit04"/f) for f in ranker.MODEL_FILES]+[
             root/"fit06"/"base"/f for f in ranker.MODEL_FILES]
    calibrated = {}
    for i,(path,k,m) in enumerate(zip(paths,LABELS,models,strict=True)):
        if abs(float(m.cut)-CUTS[i//2])>1e-6 or sha(path)!=doc["weights"][i]:
            raise ValueError("Changed original decision boundary")
        row = (a if i<2 else b)["results"][path.name]
        proof_file = path.with_suffix(".pt.folds")
        if i>=2 and row["folds_sha"]!=sha(proof_file):
            raise ValueError("Unverified training predictions")
        proof = load(proof_file)
        # fit04 stored its full out-of-fold curve, without a separate digest.
        original_cut, curve = ranker.calibrate(proof["scores"],proof["targets"])
        if curve != row["curve"] or abs(original_cut-CUTS[i//2])>1e-6:
            raise ValueError("Historical calibration changed")
        for cut in CUTS:
            tag = f"{k}@{cut:.2f}"
            metrics = ranker.quality(proof["scores"],proof["targets"],cut)
            if cut==CUTS[i//2] and metrics!=row["out_of_fold"]:
                raise ValueError("No reproduction of original calibration")
            calibrated[tag] = dict(**metrics,admissible=fit_more.eligible(metrics))
    records = []
    for row in doc["records"]:
        p = root/row["job"]
        if any(sha(p/name)!=v for name,v in row["source_sha"].items()):
            raise ValueError("Unverified post-hoc outcomes")
        x = load(p/"turns.pt")
        original = read(p/"ground.json")
        other = read(p/"matched.json")[2::3]
        audit = read(p/"evidence.json")
        selected = []
        tags = []
        for k,m in zip(LABELS,models,strict=True):
            score = m.rank(x["x"])[:,1]
            if not torch.isfinite(score).all():
                raise ValueError("Invalid score")
            for cut in CUTS:
                tags.append(f"{k}@{cut:.2f}")
                selected.append(score>=cut)
        with patch.object(fork_air,"KEYS",("region",*tags)):
            choices = fork_air.manifest(x["source"].tolist(),x["age"].tolist(),
                                        torch.stack([x["choices"][:,0],*selected],1))
            results = {k:fork_air.summarize(original,other,choices,audit,k) for k in tags}
        for i,k in enumerate(LABELS):
            if results[f"{k}@{CUTS[i//2]:.2f}"]!=row["arms"][k]:
                raise ValueError("Original locked outcomes do not match")
        records.append(dict(job=row["job"], seed=row["seed"], outcomes=results))
    totals = summarize(records)
    save(output,dict(version="3.3.10-D1", code=sha(Path(__file__)), base=sha(control),
         test="sealed",role="posthoc_attribution_only",calibration=calibrated,
         n=doc["summary"]["n"], records=records, summary=totals))
    for name, item in totals.items():
        c = calibrated[name]
        print(name,"fit admissible",c["admissible"],"harm,anchors",c["harm"],c["anchors"],
              "selected,clean,gain,loss,events",*[item[k] for k in
                ("selected","clean_carry","gain","any_hit_loss","any_new_events")])


if __name__=="__main__":
    torch.set_num_threads(2)
    run(Path(sys.argv[1]))
