"""3.3.6-D2. Recompute unique-source throughput from immutable sampling records."""
from pathlib import Path
import ast
import json
import sys

from .night_ledger import digest, read


TRAIN = ["more01", "more02", "more03", "more04"]


def duration(root, job):
    event = read(root/(job+"-end.json"))
    if (event["job"] != job or event["stage"] != "finished" or event["ppo_updates"]
            or event["supervised_updates"]):
        raise ValueError("Incomplete or mixed stage")
    return event["finished"]-event["start"]


def breakdown(root, job):
    """Take phase boundaries from the first heartbeat for each phase."""
    stages = []
    for text in (root/(job+".log")).read_text(encoding="utf8").splitlines():
        if not text.startswith("{'version':"):
            continue
        row = ast.literal_eval(text)
        name = row["stage"]
        if row["job"] != job:
            raise ValueError("Unexpected log entry")
        if not stages or stages[-1][0]!=name:
            stages.append((name,row["start"] if not stages else row["heartbeat"]))
    expected = ["setup","fast_ground","turn_restoration","turn_screen","turn_stress","finished"]
    if job=="more04":
        expected = ["setup","fast_ground","turn_restoration","failed"]
    if job=="resume04":
        expected[1] = "validating_original"
    if [k for k,v in stages] != expected:
        raise ValueError("Incomplete timing record")
    costs = {key:b-a for (key,a),(_,b) in zip(stages[:-1],stages[1:],strict=True)}
    if job=="more04":
        more = breakdown(root,"resume04")
        costs["setup"] += more.pop("setup")+more.pop("validating_original")
        costs["turn_restoration"] += more.pop("turn_restoration")
        costs.update(more)
    return costs


def source(root, job):
    folder = root/("resume04" if job=="more04" else job)
    result = read(folder/"result.json")
    phase = breakdown(root,job)
    time = duration(root,folder.name)
    if job=="more04":
        failed = read(root/"more04-end.json")
        original = result["resume"]
        if (failed["stage"]!="failed" or original["end"]!=digest(root/"more04-end.json")
                or original["initial_seconds"]!=failed["finished"]-failed["start"]
                or any(digest(root/job/key)!=v or digest(folder/key)!=v for key,v in original["original"].items())):
            raise ValueError("Unaccounted first pass")
        time += original["initial_seconds"]
    audit = read(root/"lift-audits"/(job+".json"))
    pre = read(folder/"screen.json")
    repeated = read(folder/"stress.json")
    base = read(folder/"ground.json")
    role = "train" if job in TRAIN else "benchmark_only"
    if (result["role"]!=role or result["test"]!="sealed" or result["job"]!=job or result["new_tips"]
            or len(base)!=512 or len(pre)!=result["candidates"] or result["seed"]!=audit["seed"]
            or role!=audit["role"] or len({r["source"] for r in pre})!=len(pre)
            or abs(result["seconds"]-time)>.25 or abs(sum(phase.values())-time)>.25
            or any(v<=0 for v in phase.values())):
        raise ValueError("Incorrect sample or duration")
    for item in ("ground.json","screen.json","stress.json","restore.json","lift.json"):
        if digest(folder/item) != result["evidence"][item]:
            raise ValueError("Changed records")
    chosen, perfect, harmed = [], [], []
    paired_harm = set()
    for row in pre+repeated:
        if pre[row["index"]]["source"]!=row["source"] or len(row["trials"]) not in (2,8):
            raise ValueError("Changed source")
        src = row["source"]
        if any(t["lost"] or t["repeat_loss"] or t["new_events"] or t["repeat_events"]
               for t in row["trials"]):
            paired_harm.add(src)
        if src in paired_harm or any(t["original_events"] or (base[src]["success"] and not t["hit"])
                or (base[src]["clean_carry"] and not t["outcome"]) for t in row["trials"]):
            harmed.append(src)
    for row in repeated:
        j,idx = row["source"],row["index"]
        initial = pre[idx]["trials"]
        trials = row["trials"]
        if len(trials)!=8 or len(initial)!=2 or not all(t["win"] for t in initial):
            raise ValueError("Missing repeated test")
        voters = sum(t["win"] for t in trials)
        if (not base[j]["success"] and j not in harmed and voters>=6 and
                all(t["actual"] and t["response"]["ok"] and not (t["base_hit"] or t["sham"]
                    or t["control"]) for t in trials+initial)):
            chosen.append(idx)
            if voters==8:
                perfect.append(idx)
    if chosen!=result["positive"] or perfect!=result["perfect"]:
        raise ValueError("Inconsistent admission")
    selected = [pre[j]["source"] for j in chosen]
    return dict(job=job,role=role,seed=result["seed"],seconds=time,buckets=phase,
                raw_steps=result["steps"],n=len(base),opportunities=result["opportunities"],
                eligible=len(pre),two_wins=len(repeated),positive=len(selected),all_wins=len(perfect),
                original_clean=result["original_clean"],harm=sorted(set(harmed)),paired_harm=sorted(paired_harm),
                initial_only=sorted(set(harmed)-paired_harm),
                prefixes=audit["episodes"],prefix_frames=audit["frames"],servo_error=audit["max_servo_error_rad"],
                source_ids=selected,per_hour=len(selected)*3600/time,
                physical_source_hash=digest(folder/"result.json"),
                prefix_audit_hash=digest(root/"lift-audits"/(job+".json")))


def total(rows):
    if not rows or any(r["role"]!="train" for r in rows):
        raise ValueError("Only new training sources count")
    keys = [(r["seed"],j) for r in rows for j in r["source_ids"]]
    if len(set(keys))!=len(keys) or len(set(r["seed"] for r in rows))!=len(rows):
        raise ValueError("Duplicate source")
    d = {k:sum(r[k] for r in rows) for k in ("seconds","raw_steps","n","opportunities","eligible",
            "two_wins","positive","all_wins","original_clean","prefixes","prefix_frames")}
    d.update(per_hour=d["positive"]*3600/d["seconds"],per_ground=d["positive"]/d["n"],
             per_eligible=d["positive"]/d["eligible"],raw_per_second=d["raw_steps"]/d["seconds"],
             buckets={k:sum(r["buckets"][k] for r in rows) for k in rows[0]["buckets"]},
             harm_count=sum(len(r["harm"]) for r in rows),
             paired_harm_count=sum(len(r["paired_harm"]) for r in rows))
    return d


def report(root, jobs):
    before = read(root/"gate04-registered"/"training.json")
    old = []
    for pool,turn,paired in (("batch00","turn00b","bound00"),("additional01","turn01","bound01")):
        cost = read(root/pool/"collected.json")["seconds"] + duration(root,turn) + duration(root,paired)
        selected = [r["source"] for r in before if r["pool"]==pool and r["positive"]]
        old.append(dict(pool=pool,seconds=cost,positive=len(selected),source_ids=selected,
                        per_hour=len(selected)*3600/cost))
    rate = 3600*sum(r["positive"] for r in old)/sum(r["seconds"] for r in old)
    repeat = source(root,"speed01")
    a, b = set(old[0]["source_ids"]), set(repeat["source_ids"])
    overlap = dict(common=sorted(a&b),only_original=sorted(a-b),only_repeat=sorted(b-a))
    rows = [source(root,job) for job in jobs]
    combined = total(rows) if rows else {}
    if combined:
        combined["relative_yield"] = combined["per_hour"]/rate
        if any(r["seed"] in {x["seed"] for x in before} for r in rows):
            raise ValueError("Repeated old pool in new table")
    return dict(version="3.3.6-D2",prior=old,reference_per_hour=rate,repeat=repeat,
                overlap=overlap,training=rows,combined=combined,test="sealed",
                scope="Stage clocks including rests and saves. No policy, held-out or diagnostic cost.")


if __name__=="__main__":
    root = Path(sys.argv[1])
    jobs = [k for k in TRAIN if (root/(("resume04" if k=="more04" else k)+"-end.json")).exists()]
    result = report(root,jobs)
    print("previous",result["reference_per_hour"],"benchmark",result["repeat"]["per_hour"])
    print(result["combined"])
    if "--write" in sys.argv:
        if jobs!=TRAIN:
            raise ValueError("Not all pools have closed")
        with (root/"yield06.json").open("x",encoding="utf8") as out:
            json.dump(result,out,indent=2,allow_nan=False)
            out.write("\n")
