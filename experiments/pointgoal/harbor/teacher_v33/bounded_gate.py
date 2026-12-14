"""3.3.4-R1. Freeze training results before generating the independent pool."""
from pathlib import Path
import sys
import time

from harbor.pointgoal.core import sha
from . import bounded_study as study, pool
from .brake import VERSION
from .capacity import reserve
from .evidence import read, save, MIN_TRAIN, MIN_VALID
from .night import Run


def records(root, name):
    folder = root/name
    spec = read(folder/"protocol.json")
    result = read(folder/"result.json")
    source = spec["pool"]
    ids, seed, stream, role = study.sample(root, source)
    if (role != "train" or spec["role"] != role or spec["version"] != VERSION
            or spec["seed"] != seed or spec["stream"] != stream or spec["indices"] != ids
            or spec["source_hashes"] != study.hashes() or result["seed"] != seed
            or read(root/(name+"-end.json")).get("result") != "training_responses_checked"):
        raise ValueError("Wrong training job, controller, seeds or selection")
    for key, file in (("screen_sha","screen.json"),("stress_sha","stress.json"),("tensor_sha","x.pt")):
        if sha(folder/file) != result[key]:
            raise ValueError("Changed paired evidence")
    pairs = read(folder/"screen.json")
    stress = read(folder/"stress.json")
    if ([r["index"] for r in pairs] != ids
            or [r["index"] for r in pairs if study.eligible(r,2)] != [r["index"] for r in stress]
            or study.summarize(pairs) != result["screen"] or study.summarize(stress) != result["stress"]
            or result["screen"]["active_tips"] or result["stress"]["active_tips"]):
        raise ValueError("Incomplete or unsafe paired trials")
    positive = [r["index"] for r in stress if study.robust(r, False)]
    if result["positive"] != positive:
        raise ValueError("Incorrect training labels")
    base = read(root/source/"states.json")
    if any(any(r[k] != value for k,value in base[r["index"]].items()) for r in pairs+stress):
        raise ValueError("Mismatch with the source state")
    return [dict(seed=seed, pool=source, job=name, index=r["index"], source=r["source"],
                 age=r["age"], stage=r["stage"], positive=r["index"] in positive) for r in pairs]


def source_rows(root, jobs):
    rows = [r for name in jobs for r in records(root, name)]
    if (len(set((r["seed"],r["source"]) for r in rows)) != len(rows)
            or sum(r["positive"] for r in rows) < MIN_TRAIN):
        raise ValueError("Insufficient independent training labels")
    return rows


def register(root, job, source, train):
    seed, stream = study.CHECK[source]
    if (root/source).exists() or (root/job).exists() or (root/(source+".lock")).exists():
        raise ValueError("Need an unobserved pool")
    rows = source_rows(root, train)
    if seed in {r["seed"] for r in rows}:
        raise ValueError("Training source overlap")
    dest = root/(job+"-registered")
    dest.mkdir()
    save(dest/"training.json", rows)
    plan = dict(version=VERSION, job=job, source=source, seed=seed, stream=stream,
                stress=stream+100, confirmation=stream+200, jobs=train,
                training_sha=sha(dest/"training.json"), source_hashes=study.hashes(),
                gate_sha=sha(Path(__file__)), selection="paired_forward_streams_only",
                time=time.time(), positives=sum(r["positive"] for r in rows),
                train_n=len(rows), test="sealed")
    save(dest/"plan.json", plan)
    print(plan, flush=True)


def check_plan(root, name):
    folder = root/(name+"-registered")
    p = read(folder/"plan.json")
    rows = source_rows(root,p["jobs"])
    source = p["source"]
    seed, stream = study.CHECK[source]
    if (p["job"] != name or p["version"] != VERSION or p["source_hashes"] != study.hashes()
            or p["gate_sha"] != sha(Path(__file__)) or p["selection"] != "paired_forward_streams_only"
            or p["training_sha"] != sha(folder/"training.json") or rows != read(folder/"training.json")
            or p["time"] >= read(root/(source+"-end.json"))["start"]
            or read(root/(source+"-end.json")).get("result") != "collected"
            or p["seed"] != seed or p["stream"] != stream or p["stress"] != stream+100
            or p["confirmation"] != stream+200 or p["positives"] != sum(r["positive"] for r in rows)
            or p["train_n"] != len(rows) or seed in {r["seed"] for r in rows}):
        raise ValueError("Changed or overlapping training and action validation")
    return p,rows


def paired_win(row, expected):
    """Only fresh matched predictions may enter an independent planner decision."""
    if len(row["trials"]) != expected:
        raise ValueError("Incorrect number of independent comparisons")
    return all(t["win"] and t["actual"] and t["action"] == 2 and not t["base_hit"]
               and t["outcome"] and not (t["sham"] or t["lost"] or t["new_events"] or t["brake"])
               for t in row["trials"])


def judge(rows, picks):
    if (len(rows)<96 or not picks or len({r["source"] for r in rows}) != len(rows)
            or not picks <= {r["source"] for r in rows}):
        raise ValueError("Insufficient or repeated first-support confirmation")
    gained, lost, events, inactive = [], [], [], []
    clean = [[0,0],[0,0]]
    drop = [[0,0],[0,0]]
    for r in rows:
        selected = r["source"] in picks
        if len(r["trials"]) != 2:
            raise ValueError("Both confirmation streams are required")
        if selected and paired_win(r,2):
            gained.append(r["source"])
        for j,t in enumerate(r["trials"]):
            if selected:
                if t["lost"]:
                    lost.append([r["source"],j])
                if t["new_events"]:
                    events.append([r["source"],j,t["new_events"]])
                if not t["actual"]:
                    inactive.append([r["source"],j])
            elif t["action"] or t["brake"]:
                raise ValueError("Policy changed after the independent choices were frozen")
            # When no intervention is selected, the simulation teacher keeps the same F trace.
            clean[j][0] += t["reference"]
            clean[j][1] += t["outcome"] if selected else t["reference"]
            drop[j][0] += t["dropped"][0]
            drop[j][1] += t["dropped"][int(selected)]
    passed = (len(gained) >= MIN_VALID and not (lost or events or inactive)
              and all(b-a >= MIN_VALID for a,b in clean))
    return dict(passed=passed, n=len(rows), selected=len(picks), clean=clean, drops=drop,
                gained=sorted(gained), lost=lost, new_events=events, inactive=inactive)


def evaluate(run):
    root = run.root
    plan, _ = check_plan(root,run.name)
    source = plan["source"]
    ids, seed, stream, role = study.sample(root,source)
    if role != "verification" or seed != plan["seed"] or stream != plan["stream"]:
        raise ValueError("Unexpected verification data")
    dest = root/run.name
    dest.mkdir()
    run.archive(study.ARCHIVE+["bounded_gate.py","pool.py"])
    report = dict(version=VERSION, validation_pool=source, n=len(ids), plan=plan,
                  passed=False, test="sealed", ppo_updates=0, supervised_updates=0)
    def stop(reason):
        report["reason"] = reason
        save(dest/"result.json",report)
        return reason
    pairs, _ = study.roll(run,dest,source,ids,2,stream,"screen")
    report["screen"] = study.summarize(pairs)
    first = [r["index"] for r in pairs if paired_win(r,2)]
    report["paired_wins"] = len(first)
    save(dest/"screen-summary.json",report)
    if report["screen"]["active_tips"] or len(first)<MIN_VALID:
        return stop("initial_check_rejected")
    more, _ = study.roll(run,dest,source,first,8,plan["stress"],"stress")
    report["stress"] = study.summarize(more)
    picks = {r["source"] for r in more if paired_win(r,8)}
    if report["stress"]["active_tips"] or len(picks)<MIN_VALID:
        return stop("repeat_check_rejected")
    save(dest/"frozen.json",dict(source=source, picks=sorted(picks), seed=plan["confirmation"],
                                  indices=ids, code=study.hashes()))
    trials, _ = study.roll(run,dest,source,ids,2,plan["confirmation"],"confirm",picks)
    result = judge(trials,picks)
    report["originally_stable_selected"] = [r["source"] for r in trials
            if r["source"] in picks and r["stage"] == "stable"]
    report.update(confirmation=result, passed=result["passed"],
                  evidence={name:sha(dest/name) for name in (
                      "screen.json","stress.json","frozen.json","confirm.json")})
    save(dest/"result.json",report)
    return "bounded_action_verified" if result["passed"] else "confirmation_rejected"


def authorized(root, name):
    plan, rows = check_plan(root,name)
    dest = root/name
    result = read(dest/"result.json")
    if (not result["passed"] or result["plan"] != plan or
            read(root/(name+"-end.json")).get("result") != "bounded_action_verified"):
        raise ValueError("Independent action check did not pass")
    for key in ("screen.json","stress.json","frozen.json","confirm.json"):
        if result["evidence"][key] != sha(dest/key):
            raise ValueError("Changed validation evidence")
    ids, seed, stream, role = study.sample(root,plan["source"])
    pairs, more, confirm = [read(dest/f"{k}.json") for k in ("screen","stress","confirm")]
    picks = {r["source"] for r in more if paired_win(r,8)}
    if (role != "verification" or seed != plan["seed"] or [r["index"] for r in pairs] != ids
            or [r["index"] for r in confirm] != ids
            or [r["index"] for r in more] != [r["index"] for r in pairs if paired_win(r,2)]
            or study.summarize(pairs)["active_tips"] or study.summarize(more)["active_tips"]
            or sorted(picks) != read(dest/"frozen.json")["picks"]
            or judge(confirm,picks) != result["confirmation"] or not result["confirmation"]["passed"]):
        raise ValueError("Invalid action confirmation")
    return rows


if __name__ == "__main__":
    root, job, source, *training = sys.argv[1:]
    root = Path(root)
    register(root,job,source,training)
    collect = Run(root,source,2500)
    with reserve():
        collect.execute(pool.collect)
    if collect.state.get("result") != "collected":
        raise SystemExit("Collection incomplete")
    Run(root,job,4400).execute(evaluate)
