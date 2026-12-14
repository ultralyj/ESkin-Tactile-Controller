"""3.4.1-A2. Summarize completed pairs without treating exposures as trials."""
from collections import defaultdict
import csv
from pathlib import Path
import sys

import numpy as np

from .audit_night import F,R,SCHEME,RISKS,read,require,save


def export(folder, rows):
    if not rows:
        return
    columns = list(dict.fromkeys(k for r in rows for k in r))
    tmp = folder.with_suffix(".writing")
    with tmp.open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f,columns)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(folder)


def intervals(pools, field, key):
    # Paired bootstrap of seed-level proportions. Never part of the selection rule.
    scores = np.array([(p[key][field]-.5*(p[F][field]+p[R][field]))/128 for p in pools])
    if len(pools)<6:
        return None
    rng = np.random.default_rng(434100)
    samples = rng.choice(scores,(10000,len(scores)),replace=True).mean(1)
    return [float(x*100) for x in np.quantile(samples,[.025,.975])]


def summarize(root):
    out = root/"audit"
    data = read(out/"current.json")
    pressure = read(out/"pressure.json")
    pools = read(out/"cases.json")
    grouped = defaultdict(lambda:defaultdict(dict))
    arrival_rows = []
    skin = defaultdict(list)
    for e in pressure["events"]:
        if e["in_complete_pool"]:
            skin[e["batch"],e["case"]].append(e)
    for path in sorted((out/"batches").glob("*.json")):
        m = SCHEME.fullmatch(path.stem)
        if not m or m[2] not in pools:
            continue
        stage,seed,dist,arm = m.groups()
        key = dist+"-"+arm
        batch = read(path)
        grouped[stage][seed][key] = batch["totals"]
        original = read(root/path.name)
        timing = read(out/"timing"/path.name)
        for a,b in zip(original["rows"],batch["rows"],strict=True):
            if not a["clean"]:
                continue
            case = a["case"]
            tick = b["hit_tick"]
            drop = timing["starts"]["dropped"][case]
            if drop:
                require(drop>tick,"drop preceding a clean hit")
            pressure_rows = skin.get((path.stem,case),[])
            pre = [e for e in pressure_rows if e["tick"]<=tick]
            arrival_rows.append(dict(stage=stage,seed=int(seed),case=case,method=key,first=tick,
                end=a["end"],extended_clean=b["extended"],drop_after_s=(drop-tick)/50 if drop else None,
                settled=a["settled"],early_action=b["before_hold"],action_by_hit=b["before_hit"],
                final_m=b["final_error_m"],end_streak=a["quiet_ticks"],failure_flags=" ".join(b["reasons"]),
                dual_by_hit=len(pre),sustained_by_hit=any(e["sustained"] for e in pre),
                dual_total=len(pressure_rows),sustained_any=any(e["sustained"] for e in pressure_rows)))
    sensors = []
    for (name,case),events in skin.items():
        force = np.asarray([e["force_N"] for e in events])
        m = SCHEME.fullmatch(name)
        sensors.append(dict(stage=m[1],seed=int(m[2]),case=case,method=m[3]+"-"+m[4],
                            n=len(events),first=events[0]["tick"],last=events[-1]["tick"],
                            moving=sum(e["base_speed_m_s"]>.03 for e in events),
                            sustained=any(e["sustained"] for e in events),
                            left_mean_N=float(force[:,0].mean()),right_mean_N=float(force[:,1].mean()),
                            clean=events[0]["clean"],settled=events[0]["settled"],first_drop=events[0]["first_drop"]))
    groups = []
    stages = {}
    for stage,by_seed in grouped.items():
        same_stage = [x for x in sensors if x["stage"]==stage]
        unique = lambda rows:len({(r["seed"],r["case"]) for r in rows})
        clean_rows = [r for r in arrival_rows if r["stage"]==stage]
        stage_info = dict(unique=len(by_seed)*128, clean_trajectories=len(clean_rows),
                         dual_scenes=unique(same_stage),sustained_scenes=unique(r for r in same_stage if r["sustained"]),
                         sustained_by_clean_hit=unique(r for r in clean_rows if r["sustained_by_hit"]),
                         sustained_and_settled=unique(r for r in clean_rows if r["sustained_any"] and r["settled"]))
        stages[stage] = stage_info
        print(stage,stage_info)
        points = list(by_seed.values())
        for key,row in data["combined"][stage].items():
            diag = data["diagnostics"][stage][key]
            trials = [r for r in clean_rows if r["method"]==key]
            require(len(trials)==row["clean"],"arrival count")
            def count(k):
                return sum(k in r["failure_flags"].split() for r in trials)
            exclusions = data["exclusions"][stage].get(key,{})
            record = dict(stage=stage,method=key,n=stage_info["unique"],changed=diag["changed_cases"],
                          first=row["first"],clean=row["clean"],extended_clean=diag["post_clean"],
                          drops_after_clean=sum(x["drop_after_s"] is not None for x in trials),
                          settled=row["settled"],changed_before_hold=diag["changed_before_hold"],
                          new_settled_vs_both=diag.get("changed_gain_settled",0),
                          loss_vs_either=diag.get("worse_vs_either_clean",0),
                          no_support=count("support"),miss=count("miss"),fast_base=count("base_v"),
                          rotating_base=count("base_w"),fast_box=count("box_v"),rotating_box=count("box_w"),
                          **{r:row[r] for r in RISKS},mean_reward=row["reward"]/stage_info["unique"],
                          fresh=row["fresh"],dual=row["dual"],moving=diag["moving_samples"],
                          moving_dual=diag["moving_dual"],
                          reasons_F=" ".join(exclusions.get(F,[])),reasons_repeat=" ".join(exclusions.get(R,[])))
            for field in ("clean","settled","dropped"):
                record[field+"_delta_pp"] = 100*sum(p[key][field]-.5*(p[F][field]+p[R][field])
                                                    for p in points)/stage_info["unique"]
                band = intervals(points,field,key)
                if band:
                    record[field+"_low_pp"],record[field+"_high_pp"] = band
            groups.append(record)
    export(out/"arrivals.csv",arrival_rows)
    export(out/"pressure_cases.csv",sensors)
    export(out/"by_method.csv",groups)
    save(out/"comparison.json",dict(version="3.4.1-A2",stages=stages,groups=groups))


if __name__=="__main__":
    summarize(Path(sys.argv[1]))
