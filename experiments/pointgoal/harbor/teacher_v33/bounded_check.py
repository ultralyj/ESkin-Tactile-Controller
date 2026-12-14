"""3.3.4-R1. Independent policy test, with the full admissible range as a control."""
import gc
import sys

import torch

from . import brake, panel
from .bounded_rank import FILES, models
from .capacity import reserve
from .evidence import read, save
from .learn import HOLDOUT
from .night import Run
from .rank_check import analyze, gather, PANEL_SEEDS, STREAMS
from .turn import Window
from .turn_check import score_decisions


LABELS = ("F", "Frepeat", "region", "first", "second")


def attribute(scores,tag,proof):
    """Do not credit successes also observed in the corresponding repeat of F."""
    f,other,t = scores["F"],scores["Frepeat"],scores[tag]
    t["brake"] = proof
    t["baseline_disagreement"] = f["hit"] != other["hit"] or f["clean"] != other["clean"]
    if tag in LABELS[2:] and t["gain"] and (proof or t["baseline_disagreement"]):
        t.update(gain=False,unconfirmed=True)


def choose(x, heads):
    if len(x)%len(LABELS) or len(heads)!=2:
        raise ValueError("Expected complete matched groups")
    width = len(LABELS)
    decisions = torch.zeros(len(x), device=x.device, dtype=torch.long)
    decisions[2::width] = torch.where(brake.permitted(x[2::width]),2,0)
    bad = torch.zeros_like(decisions, dtype=torch.bool)
    for i,net in enumerate(heads, 3):
        obs = x[i::width]
        score = net.rank(obs)
        selected = score[:,1] >= net.cut
        bad[i::width] = ~torch.isfinite(score).all(1) | (selected & ~brake.permitted(obs))
        decisions[i::width] = torch.where(selected,2,0)
    return decisions,bad


def validate_rows(rows, starts, seed, allowed, train):
    if seed in train or seed not in allowed or not 0 < len(rows)*len(LABELS) <= panel.N:
        raise ValueError("Incorrect or overlapping policy data")
    for p in rows:
        early = starts[p["index"]]
        if (p["seed"] != seed or early["stage"] == "late"
                or any(p[k] != early[k] for k in ("source","index","age"))):
            raise ValueError("Only first support may be used for a policy decision")


@torch.inference_mode()
def check(run, model_job, source):
    src = run.root/source
    sample = read(src/"sample.json")
    if sample["split"] != "policy" or sample["counts"] != HOLDOUT:
        raise ValueError("Invalid policy sample")
    nets, fit = models(run.root/model_job,"cuda")
    dest = run.root/run.name
    dest.mkdir()
    run.archive(FILES+["rank_check.py","bounded_check.py"])
    save(dest/"frozen.json",dict(version=brake.VERSION, model_job=model_job, labels=LABELS,
             seed_hashes=[v["sha"] for v in fit["results"].values()], streams=STREAMS,
             sample=sample, test="sealed"))
    reps = [[],[]]
    for folder, rows in sample["pools"].items():
        if not rows:
            continue
        path = src/folder
        seed = read(path/"spec.json")["seed"]
        validate_rows(rows,read(path/"states.json"),seed,[PANEL_SEEDS[source]+100*i for i in range(4)],
                      fit["info"]["pools"])
        ids = [p["index"] for p in rows for _ in LABELS]
        with reserve():
            replay = panel.Replay(path,len(ids))
        for rep, stream in enumerate(STREAMS):
            run.status(stage="bounded_policy", batch=folder, repetition=rep, n=len(rows), lanes=len(ids))
            out = dest/f"{folder}-{rep}"
            device = replay.env.ids.device
            window = Window(replay.env.ids)
            bad = torch.zeros_like(replay.env.ids, dtype=torch.bool)
            def decide(x):
                picked,errors = choose(x,nets)
                bad.logical_or_(errors)
                return picked
            def select(c,obs,t):
                return window.act(c,obs,decide)
            replay.noise = None
            replay.noise = panel.clouds(replay.static["size"].to(device),seed+stream)
            with brake.controller():
                scores,_ = replay.play(ids,select,out,run.check)
            if replay.env.p.history_t.any() or bad.any() or not torch.isfinite(window.x).all():
                raise ValueError("Invalid turn, restricted choice or physics")
            decisions = score_decisions(out, window, len(ids),len(LABELS))
            batch = gather(out,scores,decisions,rows,replay.env.p.arm_q,LABELS)
            proofs = brake.proof(out.with_suffix(".npz"))
            for i,r in enumerate(batch):
                for j, name in enumerate(LABELS):
                    attribute(r["scores"],name,proofs[i*len(LABELS)+j])
            save(dest/f"{folder}-{rep}-audit.json",batch)
            reps[rep].extend(batch)
        del replay
        gc.collect()
        torch.cuda.empty_cache()
    for j,r in enumerate(reps):
        save(dest/f"results-{j}.json",r)
    # Keep every loss in the primary result. Extra attribution is diagnostic only.
    from copy import deepcopy
    tied = deepcopy(reps)
    for rows in tied:
        for row in rows:
            for name in LABELS[2:]:
                if not row["choices"][name]:
                    row["scores"][name] = dict(row["scores"]["F"])
    result = analyze(reps,LABELS)
    save(dest/"result.json",dict(version=brake.VERSION, model_job=model_job,pool=source,
         diagnostic_share_noop=analyze(tied,LABELS),test="sealed",**result))
    return "policy_gate_passed" if result["passed"] else "policy_gate_failed"


if __name__ == "__main__":
    root,job,model_job,source=sys.argv[1:]
    Run(root,job,3300).execute(check,model_job,source)
