"""3.4.1. Bounded paired search. No checkpoint writes or test access."""
import argparse
import json
import shutil
import time
from pathlib import Path

from .experiment import panel, rollout


F = (0., 0)
REPEAT = (-1., 0)  # Key only. Execute F again with identical inputs.
GRID = [F, (.045, 0), (.07, 0), (.10, 0), (0., 4), (.07, 4), (.07, 3), (.045, 4)]
RISKS = ("chassis", "wrist", "tipped", "dropped", "landed", "regrasp")


def totals(rows):
    return {key:sum(x[key] for x in rows) for key in
            ("reward", "clean", "settled", "intervention", "dual", "fresh", *RISKS)}


def eligible(base, trial):
    return (trial["intervention"] > 0 and trial["clean"] >= base["clean"]
            and trial["settled"] >= base["settled"]
            and all(trial[k] <= base[k] for k in RISKS)
            and trial["reward"] > base["reward"])


def rank(pools):
    combined = {key:totals([r for pool in pools for r in pool[key]]) for key in pools[0]}
    ok = [k for k,v in combined.items() if k not in (F, REPEAT)
          and all(eligible(combined[ref], v) for ref in (F, REPEAT))]
    return sorted(ok, key=lambda k:combined[k]["reward"], reverse=True)


def regressions(pool, chosen, seed):
    failures = []
    for a,b in zip(pool[F], pool[chosen], strict=True):
        if a["case"] != b["case"]:
            raise ValueError("unpaired scenes")
        reasons = [k for k in RISKS if b[k] and not a[k]]
        reasons += [k for k in ("clean","settled") if a[k] and not b[k]]
        if reasons:
            failures.append(dict(seed=seed, case=a["case"], reasons=reasons))
    return failures


def run(root, hours):
    started = time.monotonic()
    budget = hours*3600
    root.mkdir(parents=True, exist_ok=False)
    env, actor = panel._model(128, 434100)
    report = dict(version="3.4.1", hours=hours, stages=[], status="screening", default=F)
    def save():
        report["elapsed_s"] = time.monotonic()-started
        tmp = root/"summary.tmp"
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
        tmp.replace(root/"summary.json")

    def stage(name, candidates, seed, limit, fraction):
        stop = started+budget*fraction-60
        pools = []
        for j in range(limit):
            pool = {}
            for b,k in [*candidates, REPEAT]:
                if time.monotonic() >= stop or shutil.disk_usage(root).free < 8*2**30:
                    return pools
                path = root/f"{name}-{seed+j}-{round(1000*b)}-{k}"
                try:
                    pool[b,k] = rollout(env, actor, seed+j, max(b,0.), k, path, stop)
                except TimeoutError:
                    return pools
            pools.append(pool)
            report["stages"].append(dict(stage=name, seed=seed+j,
                                         scores={str(k):totals(v) for k,v in pool.items()}))
            save()
        return pools

    save()
    screen = stage("screen", GRID, 434100, 10, .375)
    picks = rank(screen)[:2] if len(screen) >= 3 else []
    if picks:
        repeat = stage("repeat", [F]+picks, 435100, 18, .6875)
        picks = rank(repeat)[:1] if len(repeat) >= 4 else []
    if picks:
        chosen = picks[0]
        report["frozen"] = chosen
        save()
        check = stage("dev", [F,chosen], 436100, 26, .96875)
        report["regressions"] = [r for i,p in enumerate(check)
                                 for r in regressions(p, chosen, 436100+i)]
        if len(check) >= 6 and rank(check) and not report["regressions"]:
            gains = [sum(int(x["settled"] and x["intervention"] > 0)
                         for x in p[chosen]) - max(totals(p[r])["settled"] for r in (F,REPEAT))
                     for p in check]
            report["paired_settled_delta"] = gains
            if sum(gains) >= 3 and sum(g > 0 for g in gains) >= 2:
                report["candidate_for_review"] = chosen
    report["status"] = "review" if "candidate_for_review" in report else "keep_F"
    save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--hours", type=float, default=8.)
    args = parser.parse_args()
    if not 0 < args.hours <= 8:
        parser.error("hours must be in (0,8]")
    run(args.root, args.hours)
