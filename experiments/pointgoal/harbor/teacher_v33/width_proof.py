"""3.3.11-P8. Recheck a point-conditioned arm perturbation using recorded trajectories."""
import numpy as np
import torch

from . import grasp_width as w, phase_hold as h
from .evidence import read
from .learn import load


DYNAMIC = ("qpos","ctrl","applied_action_50hz","box_pose_50hz","error_m","height_m",
           "armor_impulse_Ns","chassis_hit_50hz","wrist_end_N","dropped","tipped")
METRICS = ("wrist","chassis","dropped","tipped")


def measured(path,state):
    obs = load(path/"ground.sensor.pt")
    src = state["source"]
    begin = obs["first"][src]
    if ((begin<0).any() or not torch.equal(begin+w.pp.pm.HORIZON,state["age"])
            or not torch.equal(obs["first"],torch.tensor(read(path/"timing.json")["first"]))):
        raise ValueError("Wrong source measurements")
    x = obs["sensors"][begin,src]
    if not w.pp.pm.near(x).all():
        raise ValueError("Trigger observation was not near")
    return x


def mix(base, suffix, ids, lane, trigger):
    doc = base.copy()
    for k in DYNAMIC:
        doc[k] = base[k].copy()
        doc[k][:,ids] = suffix[k][:,lane::4]
    doc["steps"] = base["steps"].copy()
    doc["steps"][ids] = suffix["steps"][lane::4]
    rows = h.evaluation._score(doc,doc["task"],"box")
    out = h.support.measure(doc,rows,trigger)
    doc.update(rows=rows)
    return doc,out


def audit_commands(state,traces,observed,table,spec):
    ids = state["source"].numpy()
    when = state["age"].numpy()
    m = traces["source"]
    if (not np.array_equal(np.repeat(ids,4),m)
            or not np.array_equal(np.repeat(when,4),traces["branch_frame"])
            or not np.array_equal(traces["steps"],traces["done"].argmax(0)+1)
            or not traces["done"].any(0).all() or np.any(traces["steps"]<=traces["branch_frame"])):
        raise ValueError("Changed source selection, prefix duration or termination")
    home,limits,rates = (torch.tensor(spec[k]) for k in ("home","limits","rates"))
    snapshot = state["snapshot"]
    mask = w.engage(snapshot["obs.cloud"])
    previous = snapshot["obs.proprio"][:,-14:-2]
    start = w.phase.targets.radians(previous,home,limits)
    if (start-state["ctrl"][when-1,ids,2:]).abs().max()>1e-5:
        raise ValueError("Missing reference at intervention")
    errors = {}
    for lane,name in enumerate(w.MODES):
        use = mask & (lane>=2)
        delta = w.difference(observed,table,w.WIDTH_M[lane])
        at = torch.arange(len(ids))
        clocks = torch.tensor(when)
        end = torch.tensor(traces["steps"][lane::4].copy())
        issued = torch.from_numpy(traces["applied_action_50hz"][:,lane::4])
        ctrl = torch.from_numpy(traces["ctrl"][:,lane::4])
        values = torch.zeros(5)
        last = previous
        for i in range(int((end-clocks).max())):
            t = clocks+i
            active = t<end
            target = w.command(i,last,start,delta,use,home,limits,rates)
            a = issued[t[active],at[active]]
            c = ctrl[t[active],at[active]]
            r = w.phase.targets.radians(a[:,:12],home,limits)
            old = w.phase.targets.radians(last[active],home,limits)
            now = torch.stack(((a[:,:12]-target[active]).abs().max(),a[:,12:].abs().max(),
                               c[:,:2].abs().max(),(c[:,2:]-r).abs().max(),
                               ((r-old).abs()-rates*.02).max()))
            values = torch.maximum(values,now)
            last = last.clone()
            last[active] = a[:,:12]
        if not torch.isfinite(values).all() or values.max()>1.e-5:
            raise ValueError(f"Actuation, wheel guard or slew mismatch {name}: {values}")
        errors[name] = dict(zip(("command","wheel","wheel_ctrl","arm_ctrl","rate"),values.tolist(),strict=True))
    return mask.numpy(),errors

def changed(a,b,j,start,end,order):
    if end<=start:
        return False
    sl = slice(start,end)
    ctrl = np.abs(a["ctrl"][sl,j,2:]-b["ctrl"][sl,j,2:]).max()
    delta = np.abs(a["qpos"][sl,j][:,order]-b["qpos"][sl,j][:,order]).max()
    return bool(ctrl>1e-5 and delta>1e-6)


def pair(arms,ids,times,eligible,order,name):
    refs = [arms[tag] for tag in ("prior","park","again")]
    chosen = arms[name]
    evidence = dict(active=[],physical=[],robust_saved=[],not_verified=[],disagreement=[],lost=[],
                    lost_clean=[],any_new={k:[] for k in METRICS},inactive_new={k:[] for k in METRICS},
                    side_normal_Ns={})
    for j,t,active in zip(ids.tolist(),times.tolist(),eligible.tolist(),strict=True):
        if active:
            evidence["active"].append(j)
        cases = [ref["rows"][j] for ref in refs]
        row = chosen["rows"][j]
        if any(len({r[k] for r in cases})>1 for k in h.FIELDS):
            evidence["disagreement"].append(j)
        if not row["success"] and any(r["success"] for r in cases):
            evidence["lost"].append(j)
        if not row["clean_carry"] and any(r["clean_carry"] for r in cases):
            evidence["lost_clean"].append(j)
        for key in METRICS:
            if row[key] and not all(r[key] for r in cases):
                evidence["any_new"][key].append(j)
                if not active:
                    evidence["inactive_new"][key].append(j)
        end = min(o["steps"][j] for o in [chosen,*refs])
        if all(r["dropped"] for r in cases):
            end = min(end,*[r["dropped"][:,j].argmax() for r in refs])
        effect = active and all(changed(chosen,r,j,t,end,order) for r in refs)
        if effect:
            evidence["physical"].append(j)
        if all(r["dropped"] for r in cases) and not row["dropped"]:
            evidence["robust_saved" if effect else "not_verified"].append(j)
        if active and end>=t+50:
            def normal(doc,sl):
                v = doc["armor_impulse_Ns"][sl,j,:4,0]
                return float((v[:,:2]+v[:,2:4]).mean())
            evidence["side_normal_Ns"][str(j)] = [normal(chosen,slice(t-5,t))]+[
                normal(o,slice(t+25,t+50)) for o in (*refs,chosen)]
    evidence["advance"] = bool(len(evidence["robust_saved"])>=3 and not evidence["lost"]
                           and not evidence["lost_clean"] and not any(evidence["any_new"].values()))
    return evidence


def review(path, state, view, observed, table, spec):
    mask,errors = audit_commands(state,view,observed,table,spec)
    ids = state["source"].numpy()
    t = state["age"].numpy()
    ref = read(path/"result.json")
    tags = read(path/"timing.json")["first"]
    with np.load(path/"ground.npz") as z:
        base = {k:z[k] for k in z.files if k in view and k!="source"}
    base["ctrl"] = state["ctrl"].numpy()
    for i,(j,age) in enumerate(zip(ids,t,strict=True)):
        for name in DYNAMIC:
            if not np.array_equal(np.broadcast_to(base[name][:age,j:j+1],view[name][:age,4*i:4*i+4].shape),
                                  view[name][:age,4*i:4*i+4]):
                raise ValueError("Mismatch in common history "+name)
    arms = {}
    totals = {}
    with np.load(path/"fork.npz") as prior:
        arms["prior"],totals["prior"] = mix(base,prior,ids,3,tags)
    if totals["prior"]!=ref["arms"]["park"] or arms["prior"]["rows"]!=read(path/"park-cases.json"):
        raise ValueError("The original park control changed")
    for k,tag in enumerate(w.MODES):
        arms[tag],totals[tag] = mix(base,view,ids,k,tags)
        if not all(arms[tag]["rows"][j]==arms["prior"]["rows"][j] for j in set(range(96))-set(ids)):
            raise ValueError("Non-intervened ground episode changed")
    effects = {key:pair(arms,ids,t,mask,ref["arm_q"],key) for key in w.MODES[2:]}
    return dict(arms=totals,effects=effects,protected=errors,
                cases={tag:v["rows"] for tag,v in arms.items()})
