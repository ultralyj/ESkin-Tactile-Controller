"""3.3.6-P4. Full-episode transfer. Keep the same short-prefix sources in both arms."""
from copy import deepcopy
import gc
from pathlib import Path
import sys
from unittest.mock import patch

import torch

from harbor.pointgoal import core, evaluation
from harbor.pointgoal.student import new_student
from . import fast_gate, full_targets, more_points, point_drive as drive
from . import point_lift as prior, point_probe as bc, point_servo as servo
from .capacity import reserve
from .evidence import read,save
from .learn import load,save as save_weights
from .night import Run


VERSION = "3.3.6-P4"
DEV = 4361603
BASE = "bc04"
RECIPES = ("anchors","rescues")
FILES = list(dict.fromkeys(drive.FILES+more_points.FILES+["full_targets.py","point_full.py","audit_air.py"]))


class Excluding:
    """Exclude complete episodes at index time without creating another copy of point data."""
    def __init__(self,raw,keep):
        self.raw = raw
        self.keys = keep

    def __len__(self):
        return len(self.keys)

    def index_select(self,dim,items):
        if dim!=0:
            raise ValueError("Rows only")
        return self.raw.index_select(0,self.keys[items])


def remaining(data,index,drop):
    raw,labels,eligible = data
    n = len(raw)
    mask = torch.ones(n,dtype=torch.bool)
    seen = set()
    i = 0
    for row in index:
        j = row["source"]
        if row["offset"]!=i or row["length"]<1 or j in seen:
            raise ValueError("Malformed prefix offsets")
        seen.add(j)
        if j in drop:
            mask[i:i+row["length"]] = False
        i += row["length"]
    if i!=n or not mask.any() or len(labels)!=n or len(eligible)!=n:
        raise ValueError("Invalid exclusion mask")
    keep = mask.nonzero().flatten()
    return (Excluding(raw,keep),labels[keep],eligible[keep]), sorted(seen&set(drop))


class Complete:
    """Uniform full-trajectory frame indexing, promoting only selected rows to FP32."""
    def __init__(self,old,parts,recipe):
        if recipe not in RECIPES:
            raise ValueError("No such treatment")
        self.old = old
        self.sources = []
        offset = len(old)
        for raw,correct,pivot in parts:
            if len(raw)!=len(correct) or len(raw)!=len(pivot) or pivot.dtype!=torch.bool:
                raise ValueError("Unaligned label shards")
            keys = torch.arange(len(raw)) if recipe=="rescues" else (~pivot).nonzero().flatten()
            self.sources.append((offset,offset+len(keys),raw,correct,keys))
            offset += len(keys)
        self.rows = offset

    def __len__(self):
        return self.rows

    def index_select(self,dim,ids):
        if dim!=0 or ids.ndim!=1 or (ids<0).any() or (ids>=len(self)).any():
            raise ValueError("Out of range")
        out = self.old.new_empty((len(ids),self.old.shape[1]))
        first = ids<len(self.old)
        out[first] = self.old[ids[first]]
        for a,b,raw,labels,keys in self.sources:
            where = (ids>=a)&(ids<b)
            idx = keys[ids[where]-a]
            batch = raw.index_select(0,idx).float()
            batch[:,prior.PREV] = labels[idx,:12]
            batch[:,prior.ARM] = labels[idx,12:]
            out[where] = batch
        return out


def prepare(root,check):
    old = read(root/BASE/"result.json")
    if (read(root/(BASE+"-end.json"))["result"]!="recorded_drive_diagnostic"
            or old["test"]!="sealed" or old["new_tips"] or old["plan"]["dev"]!=drive.DEV
            or old["supervised_updates"]!=4*bc.STEPS or old["ppo_updates"]):
        raise ValueError("Previous geometry controls incomplete")
    baseplan,data = prior.prepare(root,check)
    if old["plan"]["train"]!=baseplan:
        raise ValueError("Different baseline training sources")
    initial,short,home,limits,rates,bounds = data
    table,gate = fast_gate.authorized(root)
    if DEV in {prior.DEV,drive.DEV,*evaluation.SEEDS.values(),*table["info"]["pools"],gate["seed"]}:
        raise ValueError("Reused development seed")
    full = []
    filtered = []
    reports = {}
    for i,job in enumerate(more_points.JOBS):
        check()
        info,values = full_targets.verify(root,job,table,gate,home,limits,rates)
        pool = info["pool"]
        if (info!=read(root/full_targets.CHECKS/(job+".json")) or pool!=baseplan["train_jobs"][i]
                or info["seed"]!=baseplan["audits"][pool]["seed"]):
            raise ValueError("Changed full demonstration or mismatched prefix pool")
        index = read(root/pool/"lift.json")["index"]
        part,excluded = remaining(short[i],index,set(info["sources"]))
        filtered.append(part)
        reports[job] = dict(**info,excluded_prefixes=excluded,kept_prefix_rows=len(part[0]))
        full.append(values)
    datasets = {k:(Complete(initial,full,k),filtered,home,limits,rates,bounds) for k in RECIPES}
    size = {k:len(v[0]) for k,v in datasets.items()}
    if not len(initial)<size["anchors"]<size["rescues"] or (
            size["rescues"]-size["anchors"]!=sum(r["pivot_rows"] for r in reports.values())):
        raise ValueError("Missing anchor or paired arm")
    plan = dict(version=VERSION,dev=DEV,source=baseplan,records=reports,full_rows=size,
                shared_old=len(initial),test="sealed",role="training_data_ablation",
                controls=list(RECIPES),actor="geometry",steps=bc.STEPS,batch=bc.BATCH,
                input=list(bc.INPUTS),seeds=list(bc.SEEDS),prior=core.sha(root/BASE/"result.json"),
                files={name:core.sha(Path(__file__).with_name(name)) for name in FILES if name.endswith(".py")})
    return plan,datasets


def bind(raw,path,rates,summary):
    key = path.stem
    if (core.sha(path)!=summary["fit"][key]["sha"] or summary["plan"]["version"]!=VERSION
            or summary["plan"]["actor"]!="geometry" or summary["plan"]["dev"]!=DEV):
        raise ValueError("Changed candidate weights")
    weights = load(path)
    if (weights["version"]!=VERSION or weights["prior"]!=summary["plan"]["prior"]
            or weights["recipe"] not in RECIPES or weights["seed"] not in bc.SEEDS
            or key!=str(weights["seed"])+"-"+weights["recipe"]
            or not torch.equal(weights["rates"],rates.cpu())):
        raise ValueError("Incorrect calibration, recipe or seed")
    actor = drive.Actor(raw,"geometry")
    actor.load_state_dict(weights["actor"],strict=True)
    return servo.Velocity(actor,rates).eval()


def study(run):
    root = run.root
    dest = root/run.name
    dest.mkdir()
    run.archive(FILES)
    run.status(stage="checking_full_demos")
    plan,data = prepare(root,run.check)
    save(dest/"protocol.json",plan)
    run.check()
    with reserve():
        env,alg = core.build("student",96,bc.SEEDS[0],train=False)
    rates = env.p.rates[0].clone()
    if (not torch.equal(rates.cpu(),data["anchors"][4]) or not torch.equal(env.ready.cpu(),data["anchors"][2])
            or not torch.equal(env.p.limits.cpu(),data["anchors"][3])):
        raise ValueError("Different joint calibration")
    report = dict(plan=plan,fit={},ground={},contact={},paired={},new_tips={},test="sealed",ppo_updates=0)
    completed = 0
    for i,seed in enumerate(bc.SEEDS):
        if i:
            del alg,actor,raw
            gc.collect()
            torch.cuda.empty_cache()
            alg = new_student(env,seed)
        raw = alg.get_policy()
        initial = deepcopy(raw.state_dict())
        for recipe in RECIPES:
            key = f"{seed}-{recipe}"
            run.status(stage="full_student_bc",current=key,completed=completed)
            raw.load_state_dict(initial,strict=True)
            actor = drive.Actor(raw,"geometry")
            torch.manual_seed(seed)
            def progress(done):
                run.state.update(student_updates=completed+done,supervised_updates=completed+done)
            stats = prior.fit(actor,data[recipe],seed,"mixed",run.check,progress)
            completed += bc.STEPS
            run.status(student_updates=completed,supervised_updates=completed,completed=completed)
            path = dest/(key+".pt")
            save_weights(path,dict(version=VERSION,seed=seed,recipe=recipe,actor=actor.state_dict(),
                                   prior=plan["prior"],rates=rates))
            saved = load(path)
            if any(not torch.equal(v.cpu(),saved["actor"][k]) for k,v in actor.state_dict().items()):
                raise ValueError("Incorrectly saved model")
            report["fit"][key] = dict(**stats,sha=core.sha(path),seed=seed,recipe=recipe)
            save(dest/"fitted.json",report["fit"])
    report.update(student_updates=completed,supervised_updates=completed)
    del data
    gc.collect()
    reference = None
    for seed in bc.SEEDS:
        for recipe in RECIPES:
            key = f"{seed}-{recipe}"
            run.status(stage="full_student_ground",current=key)
            model = bind(raw,dest/(key+".pt"),rates,report)
            with patch.object(bc,"DEV",DEV):
                rows = bc.ground(run,model,env,dest,key,reference)
            trace = dest/(key+".npz")
            reference = reference or trace
            report["ground"][key] = bc.summarize(rows)
            report["contact"][key] = prior.contacts(trace,rows)
            if recipe=="anchors":
                baseline = rows
            else:
                change = prior.compare(baseline,rows)
                report["paired"][key] = change
                if change["new_events"]["tipped"]:
                    report["new_tips"][key] = change["new_events"]["tipped"]
            for field in ("ground","contact","paired"):
                save(dest/(field+".json"),report[field])
            if report["new_tips"]:
                save(dest/"result.json",report)
                return "full_student_new_tip"
    report["task_pass"] = all(report["paired"][f"{s}-rescues"]["passed"] for s in bc.SEEDS)
    save(dest/"result.json",report)
    return "recorded_full_diagnostic"


if __name__=="__main__":
    root,job = sys.argv[1:]
    torch.set_num_threads(2)
    Run(root,job,3300).execute(study)
