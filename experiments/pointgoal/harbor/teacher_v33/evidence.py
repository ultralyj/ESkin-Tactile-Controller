"""3.3.0. Audit physical response and test a simulation-only first-load planner.

A search decision is frozen before evaluating it with two new surface streams.
The proposal uses only simulated futures cloned from the first support state.
No post-hoc loss clock or outcome of the actual episode is a selector input.
"""
import json
from pathlib import Path
import sys

import numpy as np


HAZARDS = ("wrist","chassis","tipped")
MIN_TRAIN = 12
MIN_VALID = 4
NEW_STREAMS = (7313907, 8313917)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def proposals(actions, blocked):
    """An active proposal needs two clean rollouts, both better than the simulated F."""
    width = len(actions)
    if (width not in (3, 6) or [a["action"] for a in actions] != list(range(width))
            or not set(range(width, 6)) <= set(blocked)):
        raise ValueError("Incomplete branches")
    if any(len(a["repeats"]) != 2 for a in actions):
        raise ValueError("Missing repeats")
    if any(f["hit"] or f["clean"] for f in actions[0]["repeats"]):
        return []
    return [a["action"] for a in actions[1:] if a["action"] not in blocked and
            all(r["clean"] and not r["added"] and r["arm_changed"] > 0 and r["changed"] > 0
                for r in a["repeats"])]


def physical(ctrl, q, ages, steps, src, f, y, arm_q, shadow=None):
    if src[f] != src[y] or ages[f] != ages[y]:
        raise ValueError("Cannot compare different trajectories")
    t = int(ages[f])
    # Reject preexisting changes or a difference appearing only after trajectories diverge.
    if t and not np.array_equal(q[t-1, f], q[t-1, y]):
        raise ValueError("Prefix mismatch")
    if shadow is not None:
        frames = np.flatnonzero(shadow[t:min(steps[f],steps[y]),y]>1e-5)
        if not len(frames):
            return dict(ok=False,reason="no_executed_intervention")
        t += int(frames[0])
    z = slice(t, min(int(steps[f]), int(steps[y]), t+10))
    target = float(np.max(np.abs(ctrl[z, y, 2:]-ctrl[z, f, 2:])))
    arm = float(np.max(np.abs(q[z, y][:, arm_q]-q[z, f][:, arm_q])))
    return dict(begin=t, servo_rad=target, joint_rad=arm, ok=bool(target>1e-5 and arm>1e-5))


def data(path):
    with np.load(path) as d:
        return [d[k] for k in ("ctrl","qpos","branch_frame","steps","source")]


def audit_search(folder, arm_q, blocked):
    """Reconcile every repeated rescue with the applied servo and joint response."""
    from .diagnose import actions
    pairs = read(folder/"pairs.json")
    states = read(folder/"states.json")
    if len(pairs)!=len(states) or len(pairs)!=read(folder/"search.json")["states"]:
        raise ValueError("Incomplete search")
    order = sorted(range(len(pairs)),key=lambda i:states[i]["age"])
    verified, picks, audit = set(), [], []
    width = 512//6
    for start in range(0,len(pairs),width):
        candidates = []
        for col, ix in enumerate(order[start:start+width]):
            r = pairs[ix]
            if r["index"] != ix or any(r[k]!=v for k,v in states[ix].items()):
                raise ValueError("Mismatch in state order")
            options = proposals(r["actions"], blocked)
            if r["stage"]!="stable" and set(options)!=set(r["positives"])-blocked:
                raise ValueError("Command not confirmed")
            if options:
                candidates.append((6*col, ix, options))
            if r["stage"] in ("loaded","stable"):
                picks.append(dict(index=ix, source=r["source"], age=r["age"],
                                  action=options[0] if options else 0))
        if not candidates:
            continue
        for rep in range(2):
            path = folder/"search"/f"batch-{start}-{rep}.npz"
            ctrl, q, ages, steps, src = data(path)
            for f, ix, options in candidates:
                r = pairs[ix]
                if int(src[f])!=r["source"] or int(ages[f])!=r["age"]:
                    raise ValueError("Bad source mapping")
                for action in options:
                    response = physical(ctrl,q,ages,steps,src,f,f+action,arm_q)
                    audit.append(dict(index=ix,source=r["source"],action=action,rep=rep,**response))
                    if r["stage"]!="stable" and response["ok"]:
                        verified.add(r["source"])
    if len({p["source"] for p in picks})!=len(picks):
        raise ValueError("Duplicate first support states")
    ok = all(a["ok"] for a in audit)
    return dict(seed=read(folder/"spec.json")["seed"], verified=sorted(verified) if ok else [],
                n=len(verified) if ok else 0, first_support=len(picks), picks=picks, physical=ok,
                responses=audit, actions=actions(pairs,blocked))


def judge(picks, runs):
    if len({p["source"] for p in picks})!=len(picks):
        raise ValueError("Repeated source in independent gate")
    if len(runs) != 2 or any(len(rows)!=len(picks) for rows in runs):
        raise ValueError("Paired repeats required")
    gains, lost, new_events, failures = [], [], [], []
    for i,p in enumerate(picks):
        win = []
        for rep, rows in enumerate(runs):
            r = rows[i]
            key = p["source"]
            if r["source"]!=key or r["action"]!=p["action"]:
                raise ValueError("Selector changed during validation")
            f, y = r["F"], r["Y"]
            if (f["clean_carry"] and not y["clean_carry"]) or (f["success"] and not y["success"]):
                lost.append([rep,key])
            events = [k for k in HAZARDS if y[k] and not f[k]]
            if events:
                new_events.append([rep,key,events])
            if p["action"] and (not y["arm_changed"] or not r["response"]["ok"]):
                failures.append([rep,key])
            win.append(bool(p["action"] and y["arm_changed"] and r["response"]["ok"]
                            and y["clean_carry"] and not f["success"] and not events))
        if all(win):
            gains.append(key)
    clean = [[sum(r[k]["clean_carry"] for r in run) for k in ("F","Y")] for run in runs]
    return dict(n=len(picks), selected=sum(p["action"]>0 for p in picks), clean=clean, gains=gains,
                lost=lost, new_events=new_events, no_effect=failures,
                passed=len(set(gains))>=MIN_VALID and not (lost or new_events or failures))


def confirm(run, folder, picks, arm_q, *, dest=None, streams=NEW_STREAMS, blocked=None, delayed=False):
    import torch
    from . import panel
    dest = run.root/"confirmation" if dest is None else dest
    dest.mkdir()
    if len(set(streams))!=2 or len(streams)!=2:
        raise ValueError("Need two distinct continuation seeds")
    save(dest/"frozen.json",dict(picks=picks,streams=streams))
    if len(picks)<96:
        raise ValueError("Insufficient first-load coverage")
    if sum(p["action"]>0 for p in picks)<MIN_VALID:
        return dict(passed=False, reason="too_few_independent_proposals")
    if blocked is None:
        blocked = set(read(run.root/"blocked.json"))
    if any(p["action"] in blocked for p in picks):
        raise ValueError("Unsafe action")
    batches = []
    group, size = [], 0
    for p in picks:
        n = 1+int(bool(p["action"]))
        if size+n > panel.N:
            batches.append(group)
            group, size = [], 0
        group.append(p)
        size += n
    batches.append(group)
    reps = []
    with torch.inference_mode():
        replay = panel.Replay(folder, panel.N)
        for rep, seed in enumerate(streams):
            run.check()
            run.status(stage="action_confirmation", replay=rep, selected=sum(bool(p["action"]) for p in picks))
            device = replay.env.p.q.device
            replay.noise = None
            replay.noise = panel.clouds(replay.static["size"].to(device),seed)
            full = []
            for j, group in enumerate(batches):
                ids, plan, lanes = [], [], []
                for p in group:
                    f = len(ids)
                    ids.append(p["index"])
                    plan.append(0)
                    if p["action"]:
                        ids.append(p["index"])
                        plan.append(p["action"])
                    lanes.append((f,len(ids)-1))
                chosen = replay.env.ids.new_zeros(panel.N)
                chosen[:len(plan)] = chosen.new_tensor(plan)
                def choose(c, obs, t):
                    return chosen if t==0 else None
                out = dest/f"trial-{rep}-{j}"
                scores,_ = replay.play(ids,choose,out,run.check)
                arrays = data(out.with_suffix(".npz"))
                shadow=None
                if delayed:
                    with np.load(out.with_suffix(".npz")) as trace:
                        shadow=trace["delta"]
                for p,(f,y) in zip(group,lanes,strict=True):
                    if scores[f]["source"]!=p["source"] or scores[f]["changed"]:
                        raise ValueError("Wrong F")
                    response = physical(*arrays,f,y,arm_q,shadow) if y!=f else None
                    full.append(dict(**p,F=scores[f],Y=scores[y],response=response))
            save(dest/f"scored-{rep}.json",full)
            reps.append(full)
    return judge(picks,reps)


def arm_indices():
    from tacdex.model import ARMS, build_model
    model, _ = build_model(sensors=True)
    return [int(model.joint(j).qposadr[0]) for j in ARMS]


def process(run):
    from .night import VERSION
    from harbor.pointgoal.core import sha
    run.archive(["evidence.py","policy.py","panel.py","diagnose.py","night.py","PLAN.md"])
    root = run.root
    arm_q = arm_indices()
    blocked = set(read(root/"blocked.json"))
    seeds = set()
    pools = sorted(p.parent for p in root.glob("batch[0-9]*/search.json"))
    independent = root/"action_check"
    if not pools:
        raise ValueError("No training data")
    reports = {}
    for folder in pools+[independent]:
        run.check()
        spec = read(folder/"spec.json")
        if (spec["seed"] in seeds or spec["version"]!=VERSION or
                spec["policy"]!=sha(Path(__file__).with_name("policy.py")) or
                spec["module"]!=sha(Path(__file__).with_name("panel.py")) or
                not set(read(folder/"search.json")["blocked"])<=blocked):
            raise ValueError("Invalid frozen pool")
        seeds.add(spec["seed"])
        run.status(stage="servo_audit", folder=folder.name)
        report = audit_search(folder,arm_q,blocked)
        save(root/(folder.name+"-responses.json"),report)
        reports[folder.name]=report
    n = sum(reports[f.name]["n"] for f in pools)
    result = dict(version=VERSION, training_unique=n, independent_seed=reports[independent.name]["seed"],
                  blocked=sorted(blocked), physical=all(r["physical"] for r in reports.values()),
                  passed=False)
    if result["physical"] and n>=MIN_TRAIN:
        result["confirmation"] = confirm(run,independent,reports[independent.name]["picks"],arm_q)
        result["passed"]=result["confirmation"]["passed"]
    save(root/"gate.json",result)
    return "actions_verified" if result["passed"] else "actions_rejected"


if __name__=="__main__":
    from .night import Run
    Run(sys.argv[1],"evidence",2400).execute(process)
