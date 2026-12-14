"""3.3.2. Independent, frozen action screen before learning from hold demonstrations."""
from pathlib import Path
import sys
from unittest.mock import patch

from .night import Run
from .evidence import read,save,proposals,confirm,arm_indices,MIN_TRAIN
from . import panel
from .hold import Hold
from .pool import ROLES
from .stress_audit import stream_ids, audit
from .capacity import reserve
from harbor.pointgoal.core import sha

PRIORITY = (2,5,3,4,1)
VALIDATION_STREAMS = (7313907,8313917)


def protocol(root, validation_name):
    """Freeze the permissible actions and final draws before a new scene seed runs."""
    design=read(root/validation_name/"design.json")
    pool=design["pool"]
    if pool not in ROLES or ROLES[pool][1]!="verification":
        raise ValueError("Not a registered action verification pool")
    sequence=int(pool[-2:])
    excluded=set() if sequence==1 else {3,4,5}
    if (set(design.get("excluded",[]))!=excluded or len(design["names"])!=6-len(excluded)
            or (excluded and design.get("variant")!="latch")):
        raise ValueError("Verification options differ from the declared protocol")
    return excluded,tuple(seed+100*(sequence-1) for seed in VALIDATION_STREAMS)


def robust(r, verification):
    return (r["n"]==8 and r["gain"]>=(8 if verification else 6)
            and not (r["loss"] or r["added"] or r["sham"]))


def manifest(root, name, blocked, verification):
    folder=root/name
    design=read(folder/"design.json")
    src=root/design["pool"]
    spec=read(src/"spec.json")
    expected=(431303,"train") if design["pool"]=="batch00" else ROLES[design["pool"]]
    if (spec["seed"]!=design["seed"] or spec["seed"]!=expected[0] or
            (expected[1]=="verification")!=verification or design["version"]!="3.3.2" or
            design["control"]!=sha(Path(__file__).with_name("hold.py")) or
            spec["policy"]!=sha(Path(__file__).with_name("policy.py"))):
        raise ValueError("Unregistered split, modified action or incompatible observation")
    records=read(folder/"pairs.json")
    if len(records)!=len(design["indices"]):
        raise ValueError("Incomplete pilot")
    stress=root/(name+"_stress")
    stress_design=read(stress/"spec-stress.json")
    if (stress_design["pool"]!=design["pool"] or stress_design["branch"]!=name or
            stress_design["draws"]!=8 or stress_design["seed"] in VALIDATION_STREAMS):
        raise ValueError("Wrong stress trials")
    responses=read(stress/"summary.json")["by_option"]
    verified={(a["index"],a["action"]) for a in responses if robust(a,verification)}
    states=read(src/"states.json")
    rows=[]
    for r,idx in zip(records,design["indices"],strict=True):
        if r["stage"]=="late" or any(r[k]!=v for k,v in states[idx].items()):
            raise ValueError("Need aligned early-support observations")
        options=proposals(r["actions"],blocked)
        valid=[a for a in PRIORITY if a in options and (idx,a) in verified]
        if not verification and r["stage"]=="stable":
            valid=[]
        # The original ground outcome is not a selector input on the verification split.
        rows.append(dict(pool=design["pool"],job=name,seed=design["seed"],index=idx,
                         source=r["source"],age=r["age"],valid=valid,action=valid[0] if valid else 0))
    if verification and {r["index"] for r in rows}!={s["index"] for s in states if s["stage"]!="late"}:
        raise ValueError("Every verified first support must be included")
    return rows


def screen(run, train_names, validation_name):
    root=run.root
    names=[*train_names,validation_name]
    # A new tip in the independent sample rejects this candidate. It cannot
    # alter the training data, choice priority or mask of the fitted head.
    excluded,confirmation_streams=protocol(root,validation_name)
    blocked=excluded | {a for name in train_names for a in read(root/name/"summary.json")["blocked"]}
    new_blocked=set(read(root/validation_name/"summary.json")["blocked"])-blocked
    data=[r for name in train_names for r in manifest(root,name,blocked,False)]
    held=manifest(root,validation_name,blocked,True)
    keys={(r["seed"],r["source"]) for r in data+held}
    if (len(data)+len(held)!=len(keys) or
            {r["seed"] for r in data}&{r["seed"] for r in held}):
        raise ValueError("Source or split overlap")
    streams=stream_ids(root,names,confirmation_streams)
    count=sum(bool(r["action"]) for r in data)
    if excluded:
        sealed=root/("declared-"+validation_name)
        plan=read(sealed/"plan.json")
        if (train_names!=plan["jobs"] or plan["source"]!=held[0]["pool"] or
                held[0]["seed"]!=plan["seed"] or data!=read(sealed/"training.json") or
                plan["time"]>=read(root/(plan["source"]+"-end.json"))["start"] or
                plan["priority"]!=[k for k in PRIORITY if k not in excluded] or
                plan["train_sha"]!=sha(sealed/"training.json") or
                plan["hold_sha"]!=sha(Path(__file__).with_name("hold.py")) or
                plan["noise"]!=streams[validation_name][0] or
                plan["streams"]!=list(confirmation_streams)):
            raise ValueError("Changed action declaration or labels after validation")
    dest=root/run.name
    dest.mkdir()
    run.archive(["motion_gate.py","night.py","hold.py","panel.py","policy.py","evidence.py",
                 "stress.py","stress_audit.py","pool.py","pilot.py","declare.py","capacity.py"])
    save(dest/"training.json",data)
    arm_q=arm_indices()
    save(dest/"streams.json",streams)
    for job in names:
        run.status(stage="checking_stress",origin=job)
        detail=audit(root,job,arm_q,run.check)
        save(dest/(job+"-physical.json"),detail)
        new_blocked.update(set(detail["tipped"])-blocked)
    run.status(stage="independent_actions",n_positive=count,blocked=sorted(blocked))
    if new_blocked:
        save(dest/"result.json",dict(version="3.3.2",passed=False,reason="new_tip",
             rejected=sorted(new_blocked),blocked=sorted(blocked),updates=0,test="sealed"))
        return "actions_rejected"
    if count<MIN_TRAIN:
        return "insufficient_training_labels"
    with reserve(), patch.object(panel,"Control32",Hold):
        result=confirm(run,root/held[0]["pool"],held,arm_q,dest=dest/"confirmation",
                       streams=confirmation_streams,blocked=blocked,delayed=True)
    report=dict(version="3.3.2",teacher="303-F",train_jobs=train_names,validation_job=validation_name,
                excluded=sorted(excluded),blocked=sorted(blocked),n_positive=count,train_rows=len(data),validation_rows=len(held),
                confirmation=result,passed=result["passed"],test="sealed",updates=0,
                hold_sha=sha(Path(__file__).with_name("hold.py")),labels_sha=sha(dest/"training.json"))
    save(dest/"result.json",report)
    return "actions_verified" if result["passed"] else "actions_rejected"


if __name__=="__main__":
    root,name,jobs,validation=sys.argv[1:]
    Run(root,name,1400).execute(screen,jobs.split(","),validation)
