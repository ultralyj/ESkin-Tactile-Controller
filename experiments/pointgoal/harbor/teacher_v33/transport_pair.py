"""3.3.12-P9.2. Recompute paired progress from full trajectories and input journals."""
import numpy as np
import torch

from . import transport_trial_points as trial, transport_credit as credit, width_proof as prior
from .evidence import read


MODES = ("park","repeat","anchors","combined")
SENSORS = ("cloud","proprio","skin")
WAIT = trial.fit.gate.AGE-trial.p6.pm.HORIZON


def verify_commands(root, models, data, state, log):
    ids = state["source"].numpy()
    times = state["age"].numpy()
    history = log["history"]
    actions = log["commands"]
    if (history.shape!=(WAIT+1,len(ids),4,1536+47+44) or actions.shape[1:]!=(len(ids),4,9+trial.fit.DIM)
            or not np.array_equal(np.repeat(ids,4),data["source"])
            or not np.array_equal(np.repeat(times,4),data["branch_frame"])
            or not np.array_equal(data["done"].argmax(0)+1,data["steps"]) or not data["done"].any(0).all()):
        raise ValueError("Missing branch or incorrect recording")
    recorded = torch.cat([state["snapshot"]["obs."+k].flatten(1) for k in SENSORS],1)
    if not torch.equal(history[0],recorded[:,None].expand(-1,4,-1)):
        raise ValueError("Boundary observation changed")
    horizon = data["steps"].reshape(-1,4)-times[:,None]
    if horizon.min()<1 or horizon.max()>len(actions):
        raise ValueError("Truncated replay")
    live = torch.arange(len(actions))[:,None,None]<torch.as_tensor(horizon)
    if not torch.isfinite(actions[live]).all() or not torch.isfinite(history[live[:WAIT+1]]).all():
        raise ValueError("Nonfinite observation")
    checks = dict(command=0.,model=0.,features=0.,servo=0.,guard=0.)
    for i,k in enumerate(MODES):
        obs = history[:,:,i,:1536].reshape(WAIT+1,len(ids),2,128,6)
        active = live[:,:,i]
        motion = actions[:,:,i]
        heights = obs[:,:,:,:,2].amin(3)+.25
        if not torch.equal(heights[active[:WAIT+1]],motion[:WAIT+1,:,:2][active[:WAIT+1]]):
            raise ValueError("Height from a different clock")
        permit = torch.zeros_like(active)
        if i>=2:
            model = trial.restore(root,k,models,"cpu")
            permit[WAIT:] = (motion[WAIT:,:,:2]>trial.HEIGHT).all(2).cumprod(0).bool()
            at = active[WAIT]
            if at.any():
                features = trial.fit.inputs(obs[WAIT,at])
                err = (features-motion[WAIT,at,9:]).abs().max()
                checks["features"] = max(checks["features"],float(err))
            expected = model(motion[:,:,9:][active])
            checks["model"] = max(checks["model"],float((expected-motion[:,:,3:5][active]).abs().max()))
        if not torch.equal(permit[active],motion[:,:,2][active].bool()):
            raise ValueError("Invalid one-shot switch")
        t,n = np.nonzero(active.numpy())
        line = times[n]+t
        j = 4*n+i
        commands = data["applied_action_50hz"]
        previous = commands[line-1,j]
        issued = commands[line,j]
        saved = motion[active].numpy()
        wanted = np.where(saved[:,2:3].astype(bool),saved[:,3:5],0.)
        bound = np.asarray(trial.LIMITS)
        expected = previous[:,12:]+np.clip(wanted-previous[:,12:],-bound,bound)
        checks["command"] = max(checks["command"],float(np.abs(saved[:,5:7]-expected).max()))
        checks["guard"] = max(checks["guard"],float(np.abs(saved[:,7:9]-issued[:,12:]).max()))
        if not np.array_equal(issued[:,:12],previous[:,:12]):
            raise ValueError("An arm command changed")
        delta = data["ctrl"][line,j,2:]-data["ctrl"][times[n]-1,j,2:]
        checks["servo"] = max(checks["servo"],float(np.abs(delta).max()))
    if not np.isfinite(list(checks.values())).all() or max(checks.values())>1.e-5:
        raise ValueError(f"Control mismatch {checks}")
    return checks


def distance_start(refs, actual, j, start, stop):
    if stop<=start:
        return -1
    q = actual["qpos"][start:stop,j,:2]
    gap = [np.linalg.norm(q-r["qpos"][start:stop,j,:2],axis=1) for r in refs]
    after = np.flatnonzero(np.minimum.reduce(gap)>credit.MIN_MOVE)
    return int(start+after[0]) if len(after) else -1


def consistent(refs, actual, j, start, switch, sensors, arm):
    if switch<start or switch>=min(o["steps"][j] for o in (*refs,actual)):
        return False
    if not all(credit.maximum(sensors[:,arm]-sensors[:,k])<=credit.TOL for k in (0,1)):
        return False
    for ref in refs:
        for name in prior.DYNAMIC:
            a,b = (d[name][start:switch,j] for d in (ref,actual))
            if np.issubdtype(a.dtype,np.bool_):
                if not np.array_equal(a,b):
                    return False
            elif not credit.maximum(a-b)<=credit.TOL:
                return False
        u,v = (d["applied_action_50hz"][switch,j] for d in (ref,actual))
        if credit.maximum(u[:12]-v[:12])>credit.TOL or credit.maximum(u[12:]-v[12:])<=credit.TOL:
            return False
    return True


def effects(arms, summary, ids, times, history, i):
    refnames = MODES[:2]
    refs = [arms[name] for name in refnames]
    name = MODES[i]
    value = arms[name]
    ticks = summary[name]["ticks"]
    result = dict(issued=[],matched=[],physical=[],air_moved=[],robust_half=[],robust_hit=[],
                  robust_clean=[],lost=[],different_controls=[],added={k:[] for k in prior.METRICS},
                  details=[])
    for row,(j,start) in enumerate(zip(ids.tolist(),times.tolist(),strict=True)):
        control = [r["rows"][j] for r in refs]
        chosen = value["rows"][j]
        if any(control[0][k]!=control[1][k] for k in (*prior.METRICS,"success","clean_carry")):
            result["different_controls"].append(j)
        if any(r[k] and not chosen[k] for r in control for k in ("success","clean_carry")):
            result["lost"].append(j)
        for k in prior.METRICS:
            if chosen[k] and not all(r[k] for r in control):
                result["added"][k].append(j)
        switch = start+WAIT
        if switch>=value["steps"][j] or credit.maximum(value["applied_action_50hz"][switch,j,12:])<=credit.TOL:
            continue
        result["issued"].append(j)
        if not consistent(refs,value,j,start,switch,history[:,row],i):
            continue
        result["matched"].append(j)
        stop = min(credit.before_event(summary[tag]["ticks"],j,int(arms[tag]["steps"][j]))
                   for tag in (*refnames,name))
        moved = distance_start(refs,value,j,switch,stop)
        if moved<0:
            continue
        result["physical"].append(j)
        if chosen["task"]!="Air":
            continue
        result["air_moved"].append(j)
        half = credit.half_at(value,ticks,j,stop)
        earlier = [credit.half_at(ref,summary[k]["ticks"],j,credit.before_event(
            summary[k]["ticks"],j,int(ref["steps"][j]))) for k,ref in zip(refnames,refs,strict=True)]
        if half>moved and max(earlier)<0:
            result["robust_half"].append(j)
        if chosen["success"] and not any(r["success"] for r in control):
            at = int(round(chosen["first_s"]*50))-1
            if moved<at<stop:
                result["robust_hit"].append(j)
                if chosen["clean_carry"]:
                    result["robust_clean"].append(j)
        result["details"].append(dict(case=j,switch=switch,moved=moved,end=stop,half=half,control=earlier))
    return result


def review(path,state,view,log,root,models):
    checks = verify_commands(root,models,view,state,log)
    ids = state["source"].numpy()
    times = state["age"].numpy()
    tags = read(path/"timing.json")["first"]
    if not np.array_equal(np.array(tags)[ids]+trial.p6.pm.HORIZON,times):
        raise ValueError("Incorrect original grasp timing")
    with np.load(path/"ground.npz") as z:
        base = {k:z[k] for k in z.files if k in view and k!="source"}
    base["ctrl"] = state["ctrl"].numpy()
    for r,(j,t) in enumerate(zip(ids,times,strict=True)):
        for k in prior.DYNAMIC:
            if not np.array_equal(np.broadcast_to(base[k][:t,j:j+1],view[k][:t,4*r:4*r+4].shape),
                                  view[k][:t,4*r:4*r+4]):
                raise ValueError("History splice mismatch "+k)
    arms,summary = {},{}
    for i,name in enumerate(MODES):
        arms[name],summary[name] = prior.mix(base,view,ids,i,tags)
    by_arm = {MODES[i]:effects(arms,summary,ids,times,log["history"].numpy(),i) for i in (2,3)}
    return dict(checks=checks,counts={k:v["counts"] for k,v in summary.items()},effects=by_arm,
                scores={k:v["rows"] for k,v in arms.items()})
