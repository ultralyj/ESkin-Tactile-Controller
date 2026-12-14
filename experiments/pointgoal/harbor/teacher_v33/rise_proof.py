"""P10. Verify commands, resulting lift, late losses and events from the same state."""
import numpy as np
import torch

from . import rise_gate as gate, width_proof as old, point_phase as phase
from .evidence import read


def schedule(state,calibration):
    model = gate.width.Pads()
    snapshot = state["snapshot"]
    home,limits,rates = (torch.tensor(calibration[k]) for k in ("home","limits","rates"))
    q = snapshot["obs.proprio"][:,-14:-2]
    start = phase.targets.radians(q,home,limits)
    selector = state["source"]
    initial = state["ctrl"][state["age"]-1,selector,2:]
    if (start-initial).abs().max()>1.e-5:
        raise ValueError("Departure command does not reconstruct the reference")
    moves = {}
    for key in gate.MODES:
        amount = gate.requests(snapshot["obs.cloud"],key).numpy()
        path,valid,stats = gate.solve(model,start.numpy(),amount,limits.numpy(),rates.numpy())
        selected = valid & (amount>1.e-6)
        reference = torch.from_numpy(path)
        normalized = phase.targets.normalize(reference,home,limits).clamp(-1,1)
        moves[key] = dict(target=torch.where(torch.from_numpy(selected)[None,:,None],normalized,q),
                          valid=valid.tolist(),active=selected.tolist(),request_m=amount.tolist(),
                          maximum=stats[valid].max(0).tolist() if valid.any() else [])
    return moves


def commands(data,state,moves,static):
    ids = state["source"].numpy()
    times = state["age"].numpy()
    if (not np.array_equal(data["source"],np.repeat(ids,4))
            or not np.array_equal(data["branch_frame"],np.repeat(times,4))
            or (data["steps"]<=data["branch_frame"]).any()
            or not np.array_equal(data["steps"],data["done"].argmax(0)+1)
            or not data["done"].any(0).all()):
        raise ValueError("Incomplete continuation")
    home,limits,rates = (torch.tensor(static[k]) for k in ("home","limits","rates"))
    result = {}
    for i,key in enumerate(gate.MODES):
        steps = data["steps"][i::4]
        t,j = np.nonzero((np.arange(len(data["ctrl"]))[:,None]>=times)&
                         (np.arange(len(data["ctrl"]))[:,None]<steps))
        lane = j*4+i
        goal = moves[key]["target"][np.minimum(t-times[j],gate.TICKS-1),j]
        a = torch.from_numpy(data["applied_action_50hz"][t,lane])
        prior = torch.from_numpy(data["applied_action_50hz"][t-1,lane,:12])
        r = phase.targets.radians(a[:,:12],home,limits)
        last = phase.targets.radians(prior,home,limits)
        ctrl = torch.from_numpy(data["ctrl"][t,lane])
        peak = torch.stack(((a[:,:12]-goal).abs().max(),a[:,12:].abs().max(),
                           (ctrl[:,2:]-r).abs().max(),ctrl[:,:2].abs().max(),
                           ((r-last).abs()-.02*rates).max().clamp_min(0)))
        if not torch.isfinite(peak).all() or peak.max()>1.e-5:
            raise ValueError(f"Inconsistent action, wheel, servo or limit for {key}: {peak}")
        result[key] = peak.tolist()
    return result


def save_criteria(evidence,rows,kept):
    return [j for j in evidence["robust_saved"] if j in kept and not rows[j]["landed"]
            and not rows[j]["regrasp"] and not any(rows[j][k] for k in old.METRICS)]


def uninterrupted(doc,j,t):
    end = int(doc["steps"][j])
    arms = doc["armor_impulse_Ns"][t:end,j]
    sides = arms[:,:2]+arms[:,2:4]
    return bool(t<end and (doc["height_m"][t:end,j]>.05).all()
                and (sides[:,:,0]>2.e-5).all() and (sides[:,:,1]>0).all())


def count_rise(arms,totals,key,ids,ages,activity,order):
    active = np.asarray(activity,dtype=bool)
    event = old.pair(arms,ids,ages,active,order,key)
    kept = totals[key]["cases"]["still_supported"]
    actual = arms[key]
    event["held_final"] = save_criteria(event,actual["rows"],kept)
    event["recovered"] = [j for j,t in zip(ids.tolist(),ages.tolist(),strict=True)
                          if j in event["held_final"] and uninterrupted(actual,j,t)]
    event["advance"] = bool(event["advance"] and len(event["recovered"])>=3)
    matched = []
    achieved = []
    for j,t,on in zip(ids.tolist(),ages.tolist(),activity,strict=True):
        if not on:
            continue
        controls = [arms[a] for a in ("prior","park","again")]
        when = t+gate.TICKS-1
        if min(r["steps"][j] for r in [actual,*controls])<=when:
            continue
        delta = [float(actual["height_m"][when,j]-r["height_m"][when,j]) for r in controls]
        dz = float(actual["height_m"][when,j]-actual["height_m"][t-1,j])
        both = bool(dz>0. and min(delta)>.005 and j in event["physical"])
        if both:
            achieved.append(j)
        matched.append(dict(source=j,change_m=dz,relative_m=delta,above_5mm=both))
    event["measured"] = matched
    event["up"] = achieved
    return event


def review(path,state,view,static):
    moves = schedule(state,static)
    checks = commands(view,state,moves,static)
    ids = state["source"].numpy()
    times = state["age"].numpy()
    ref = read(path/"result.json")
    tags = read(path/"timing.json")["first"]
    with np.load(path/"ground.npz") as z:
        base = {k:z[k] for k in z.files if k in view and k!="source"}
    base["ctrl"] = state["ctrl"].numpy()
    for i,(j,age) in enumerate(zip(ids,times,strict=True)):
        for k in old.DYNAMIC:
            if not np.array_equal(np.broadcast_to(base[k][:age,j:j+1],view[k][:age,4*i:4*i+4].shape),
                                  view[k][:age,4*i:4*i+4]):
                raise ValueError("Changed prefix "+k)
    arms,totals = {},{}
    with np.load(path/"fork.npz") as file:
        arms["prior"],totals["prior"] = old.mix(base,file,ids,3,tags)
    if (totals["prior"]!=ref["arms"]["park"]
            or arms["prior"]["rows"]!=read(path/"park-cases.json")):
        raise ValueError("Prior control mismatch")
    for i,key in enumerate(gate.MODES):
        arms[key],totals[key] = old.mix(base,view,ids,i,tags)
    changed = {k:count_rise(arms,totals,k,ids,times,moves[k]["active"],ref["arm_q"])
               for k in gate.MODES[2:]}
    return dict(arms=totals, effects=changed, checks=checks,cases={k:v["rows"] for k,v in arms.items()},
                calibration={k:{f:a for f,a in v.items() if f!="target"} for k,v in moves.items()})
