"""3.3.11-P7. Fork the student after the point-triggered grasp, preserving its own prefix."""
import gc
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys

import numpy as np
import torch

import tacdex.env as simulator
from harbor.pointgoal import core, evaluation
from harbor.pointgoal.student import validate_inputs
from harbor.pointgoal_v3.bank import Snapshot
from . import point_phase as p6, student_turn as branches, student_support as support
from .capacity import reserve
from .evidence import read,save
from .learn import load,save as weights
from .night import Run


DEV = 4361903
JOB = "bc08"
VERSION = "3.3.11-P7"
H = 1000
KEYS = ("return","repeat","hold","park")
FILES = list(dict.fromkeys(p6.FILES+branches.FILES+["phase_hold.py","student_support.py"]))
FIELDS = ("success","clean_carry","dropped","tipped","wrist","chassis","grasp_lifted")
RISKS = ("wrist","chassis","dropped","tipped")


def eligibility(first,ends):
    t = np.array(first,dtype=int)
    if t.ndim!=1 or t.shape!=ends.shape or (t < -1).any() or (t>=ends).any():
        raise ValueError("Missing trigger or invalid episode length")
    age = t+p6.pm.HORIZON
    return np.flatnonzero((t>=0)&(age<ends)),age


def original(root,job):
    if (job!=JOB or read(root/(p6.JOB+"-end.json")).get("result")!="recorded_phase_diagnostic"
            or DEV in evaluation.SEEDS.values() or DEV==p6.DEV):
        raise ValueError("Requires a complete P6 ground trial")
    prior = read(root/p6.JOB/"result.json")
    with patch.object(p6,"DEV",DEV):
        spec,tables,p5,p3,p2 = p6.prepare(root)
    if (prior["plan"]!={**spec,"dev":p6.DEV} or prior["new_tips"] or prior["test"]!="sealed"
            or prior["ppo_updates"] or prior["supervised_updates"] or len(prior["ground"])!=6):
        raise ValueError("Incompatible P6 profile or hazard")
    plan = dict(version=VERSION,dev=DEV,base=core.sha(root/p6.JOB/"result.json"),
            point=p6.pm.source(),protocol=spec,keys=list(KEYS),test="sealed",role="development_only",
            code={k:core.sha(Path(__file__).with_name(k)) for k in FILES if k.endswith(".py")})
    return plan,tables,p5,p3,p2


def baseline(root,env,alg,seed,docs):
    plan,tables,p5,p3,p2 = docs
    rates = env.p.rates[0].clone()
    if (not torch.equal(rates.cpu(),torch.tensor(plan["protocol"]["rates"]))
            or not torch.equal(env.ready.cpu(),torch.tensor(plan["protocol"]["home"]))
            or not torch.equal(env.p.limits.cpu(),torch.tensor(plan["protocol"]["limits"]))):
        raise ValueError("Wrong servo calibration")
    body = p6.drive.bind(alg.get_policy(),root/p6.pf.BASE,f"{seed}-geometry",
                         p3["plan"],p3["fit"],p2,rates)
    return body,rates


def steering(root,body,seed,p5,n,device):
    return p6.pf.steering(root/p6.BASE/f"{seed}-face.pt",body,p5["plan"],p5["fit"],n,device)


class Collect:
    def __init__(self,env,actor):
        self.env = env
        self.model = actor
        self.sensor_bank = branches.SensorBank(env,SimpleNamespace(env=env))
        self.records = []
        self.regs = []
        self.surfaces = []
        self.produce = simulator.sample_surface

    def sample(self,kind,size,count=128,generator=None):
        if count!=128 or kind!="box" or len(size)!=96:
            raise ValueError("Unknown observation sampling")
        x = self.produce(kind,size,count=count,generator=generator)
        self.surfaces.append(x.clone())
        return x

    def eval(self):
        self.model.eval()
        return self

    def __call__(self,obs):
        t = self.model.t
        if t:
            self.regs.append(self.env.p.ctrl.clone())
        # Snapshot before computing the first resumed action and advancing the latch.
        first = self.model.first
        switch = (first>=0)&(first+p6.pm.HORIZON==t)
        ready = switch & ~self.env.reached & ~self.env.tipped
        ids = self.env.ids[ready]
        if len(ids):
            base = self.model.baseline
            self.records.append((ids,self.sensor_bank.save(ids),base.high[ids],base.first[ids]))
        return self.model(obs)


def capture(run,dest,seed,docs):
    run.status(stage="point_hold_ground",seed=seed,lanes=96)
    with reserve():
        env,alg = core.build("student",96,p6.bc.SEEDS[0],train=False)
    body,rates = baseline(run.root,env,alg,seed,docs)
    driver = steering(run.root,body,seed,docs[2],96,rates.device)
    actor = p6.Phase(driver,docs[1],"conditioned",96,env.ready,env.p.limits,rates).eval()
    collector = Collect(env,actor)
    with patch.object(p6.bc,"DEV",DEV),patch.object(simulator,"sample_surface",collector.sample):
        originals = p6.bc.ground(run,collector,env,dest,"ground",None)
    collector.regs.append(env.p.ctrl.clone())
    timing = p6.confirm(actor,dest/"ground.npz")
    save(dest/"timing.json",timing)
    if (actor.t!=H or len(collector.surfaces)!=H+2 or not collector.records
            or len(collector.regs)!=H or env.p.history_t.any()):
        raise ValueError("Unexpected sensor draws, clock or dynamics")
    with np.load(dest/"ground.npz") as z:
        ids,when = eligibility(timing["first"],z["steps"])
    src,snaps,high,latched = zip(*collector.records,strict=True)
    src = torch.cat(src)
    order = torch.argsort(src)
    snap = Snapshot.cat(snaps).select(order)
    src = src[order].cpu()
    if not np.array_equal(ids,src.numpy()):
        raise ValueError("Skipped or repeated continuation")
    # Reset draws the fixed target first. Observation zero, then 1..1000 follow.
    noise = torch.stack(collector.surfaces[1:]).cpu()
    regs = torch.stack(collector.regs).cpu()
    storage = dict(source=src,age=torch.tensor(when[ids]),high=torch.cat(high)[order].cpu(),
                   latched=torch.cat(latched)[order].cpu(),snapshot={k:v.cpu() for k,v in snap.data.items()},
                   ctrl=regs,noise=noise)
    weights(dest/"state.pt",storage)
    metadata = dict(seed=seed,sources=ids.tolist(),age=when[ids].tolist(),sample_count=len(noise),
             state=core.sha(dest/"state.pt"),ground=timing["trace_sha"],test="sealed")
    save(dest/"source.json",metadata)
    return originals,metadata


def intervene(continuation,previous,mode):
    if mode in KEYS[:2]:
        return continuation
    if mode not in ("hold","park"):
        raise ValueError("Unknown hold diagnostic")
    wheels = continuation[:,12:]
    if mode=="park":
        wheels = torch.zeros_like(wheels)
    return torch.cat((previous[:, :12],wheels),1)


class Resume:
    def __init__(self,driver,src,record,mode):
        self.driver = driver
        self.mode = mode
        self.src = src
        self.index = src.new_zeros(96)
        self.index[src] = torch.arange(len(src),device=src.device)
        driver.high[src] = record["high"].to(src.device)
        driver.first[src] = record["latched"].to(src.device)

    def __call__(self,obs):
        validate_inputs(obs)
        # Preserve the original 96-row network shape and positions for the first command.
        # The models are row-local. Missing rows are detached copies of the first active row.
        original = self.driver({k:v[self.index] for k,v in obs.items()})[self.src]
        return intervene(original,obs["proprio"][:,-14:],self.mode)


def join(folder,state,suffix,src,age):
    with np.load(folder/"ground.npz") as z:
        prefix = {k:z[k] for k in suffix if k not in ("ctrl","done")}
        prefix["ctrl"] = state["ctrl"].numpy()
        prefix["done"] = np.arange(H)[:,None]+1>=z["steps"]
        merged = branches.panel.splice(prefix,suffix,src,age)
        for field in ("task","initial_error_m","initial_pose","size","goal","start","rotation","initial_qpos"):
            merged[field] = z[field][src]
        merged["load_groups"] = z["load_groups"]
        if not merged["done"].any(0).all():
            raise ValueError("Missing terminal event")
        merged.update(steps=merged["done"].argmax(0)+1,source=src,branch_frame=age)
        if (merged["steps"]<=age).any():
            raise ValueError("Early terminal state was branched")
    return merged


def changed(ctrl_a,ctrl_b,q_a,q_b,indices):
    if not len(ctrl_a):
        return False
    servos = np.max(np.abs(ctrl_a[:,2:]-ctrl_b[:,2:])) > 1.e-5
    wheel = np.max(np.abs(ctrl_a[:,:2]-ctrl_b[:,:2])) > 1.e-5
    arms = np.max(np.abs(q_a[:,indices]-q_b[:,indices])) > 1.e-6
    base = np.max(np.abs(q_a[:,:7]-q_b[:,:7])) > 1.e-6
    return bool((arms and servos) or (base and wheel))


def paired(results, controls, view, indices, key):
    # Credit only drops avoided against the original and BOTH repeated handoffs.
    n = KEYS.index(key)
    if key not in KEYS[2:] or len(results)!=len(KEYS)+1:
        raise ValueError("Requires all P6 controls")
    chosen = results[n+1]
    refs = results[:3]
    evidence = dict(robust_saved=[],unverified_saved=[],lost=[],any_new={k:[] for k in RISKS},
                    disagreement=[],held_reference_rad=0.,physical=[])
    for i,j in enumerate(view["source"][::4].tolist()):
        start = int(view["branch_frame"][4*i])
        last = int(view["steps"][4*i+n])
        ref = controls["ctrl"][start-1,j,2:]
        ctrl = view["ctrl"][:,4*i+n]
        q = view["qpos"][:,4*i+n]
        hold_error = float(np.abs(ctrl[start:last,2:]-ref).max())
        if not np.isfinite(hold_error) or hold_error>1.e-5:
            raise ValueError("Held reference changed")
        evidence["held_reference_rad"] = max(evidence["held_reference_rad"],hold_error)
        applied = view["applied_action_50hz"][start:last,4*i+n]
        expected = controls["applied_action_50hz"][start-1,j,:12]
        if not np.array_equal(applied[:,:12],np.broadcast_to(expected,(len(applied),12))):
            raise ValueError("Hold did not repeat the last issued action")
        if key=="park" and (np.any(applied[:,12:]) or np.max(np.abs(ctrl[start:last,:2]))>1.e-5):
            raise ValueError("Park requested or actually applied nonzero wheel targets")
        live_until = min([last]+[int(o["steps"][j]) for o in refs])
        all_drop = all(o["rows"][j]["dropped"] for o in refs)
        if all_drop:
            live_until = min(live_until,*[int(o["dropped"][:,j].argmax()) for o in refs])
        actual = (live_until>start and all(changed(ctrl[start:live_until],o["ctrl"][start:live_until,j],
                  q[start:live_until],o["qpos"][start:live_until,j],indices) for o in refs))
        if actual:
            evidence["physical"].append(j)
        y = chosen["rows"][j]
        if any(o["rows"][j]["success"] for o in refs) and not y["success"]:
            evidence["lost"].append(j)
        if any(len({o["rows"][j][k] for o in refs})>1 for k in FIELDS):
            evidence["disagreement"].append(j)
        for k in RISKS:
            if y[k] and not all(o["rows"][j][k] for o in refs):
                evidence["any_new"][k].append(j)
        if all_drop and not y["dropped"]:
            evidence["robust_saved" if actual else "unverified_saved"].append(j)
    return evidence


def review(folder,state,view,indices,originals):
    src = view["source"][::4]
    age = view["branch_frame"][::4]
    tags = read(folder/"timing.json")["first"]
    with np.load(folder/"ground.npz") as z:
        ground = {k:z[k] for k in z.files if k in view and k!="source"}
    ground["ctrl"] = state["ctrl"].numpy()
    if not np.array_equal(ground["qpos"][age-1,src],state["snapshot"]["p.q"].numpy()):
        raise ValueError("Changed boundary poses")
    outcomes = []
    totals = {}
    for i,key in enumerate(("original",*KEYS)):
        doc = ground.copy()
        if i:
            for field in ("qpos","ctrl","applied_action_50hz","box_pose_50hz","error_m","height_m",
                          "armor_impulse_Ns","chassis_hit_50hz","wrist_end_N","dropped","tipped"):
                trace = ground[field].copy()
                trace[:,src] = view[field][:,i-1::4]
                doc[field] = trace
            doc["steps"] = ground["steps"].copy()
            doc["steps"][src] = view["steps"][i-1::4]
        rows = evaluation._score(doc,doc["task"],"box")
        if not i and rows!=originals:
            raise ValueError("Original scores changed")
        if any(rows[j]!=originals[j] for j in set(range(96))-set(src)):
            raise ValueError("A non-triggered case changed")
        continuous = support.measure(doc,rows,tags)
        doc.update(rows=rows)
        outcomes.append(doc)
        totals[key] = continuous
        save(folder/(key+"-cases.json"),rows)
    effects = {k:paired(outcomes,ground,view,indices,k) for k in KEYS[2:]}
    return totals,effects


def split(run,dest,seed,docs,originals,metadata):
    if (metadata["state"]!=core.sha(dest/"state.pt") or metadata["ground"]!=core.sha(dest/"ground.npz")
            or metadata!=read(dest/"source.json")):
        raise ValueError("Changed snapshot")
    state = load(dest/"state.pt")
    src = state["source"]
    times = state["age"]
    if src.tolist()!=metadata["sources"] or times.tolist()!=metadata["age"]:
        raise ValueError("Missing branch")
    lane = branches.lane_plan(len(src),len(KEYS))
    run.status(stage="point_hold_fork",seed=seed,lanes=len(lane),sources=len(src))
    with reserve():
        env,alg = core.build("student",len(lane),p6.bc.SEEDS[0],train=False)
    body,_ = baseline(run.root,env,alg,seed,docs)
    device = env.device
    src = src.to(device)
    idx = env.ids.new_tensor(lane)
    cols,age = src[idx],times.to(device)[idx]
    bank = branches.SensorBank(env,SimpleNamespace(env=env))
    obs = branches.confirm_inputs(env,bank,state,idx,age)
    if (not torch.equal(env.p.ctrl,state["ctrl"].to(device)[age-1,cols])
            or not torch.equal(obs["proprio"][:,-14:],env.previous)):
        raise ValueError("Different last command")
    actors = [Resume(steering(run.root,body,seed,docs[2],96,device),src,state,key) for key in KEYS]
    suffix, protected_error = branches.simulate(run,env,state["noise"].to(device),cols,age,actors)
    source,at = cols.cpu().numpy(),age.cpu().numpy()
    with np.load(dest/"ground.npz") as z:
        expected = z["applied_action_50hz"][at[::4],source[::4]]
    recovered = suffix["applied_action_50hz"][0].reshape(len(src),4,14)[:,:2]
    error = float(np.abs(recovered-expected[:,None]).max())
    if not np.isfinite(error) or error>1.e-6:
        raise ValueError(f"Restored student changed first command by {error}")
    merged = join(dest,state,suffix,source,at)
    np.savez_compressed(dest/"fork.npz",**merged)
    joints = env.p.arm_q
    if isinstance(joints,torch.Tensor):
        joints = joints.cpu().numpy()
    indices = np.asarray(joints,dtype=int)
    if indices.shape!=(12,):
        raise ValueError("Unknown physical arm order")
    run.check()
    totals,effects = review(dest,state,merged,indices,originals)
    result = dict(plan=metadata,arms=totals,effects=effects,order=list(KEYS),
                  restored_error=error,protected_error=protected_error,arm_q=indices.tolist(),
                  fork_sha=core.sha(dest/"fork.npz"),test="sealed")
    save(dest/"result.json",result)
    return result


@torch.inference_mode()
def study(run):
    run.status(stage="checking_point_hold")
    docs = original(run.root,run.name)
    folder = run.root/run.name
    folder.mkdir()
    run.archive(FILES)
    save(folder/"protocol.json",docs[0])
    report = dict(plan=docs[0],results={},supervised_updates=0,student_updates=0,ppo_updates=0,test="sealed")
    for seed in p6.bc.SEEDS:
        dest = folder/str(seed)
        dest.mkdir()
        run.check()
        originals,meta = capture(run,dest,seed,docs)
        gc.collect()
        torch.cuda.empty_cache()
        run.check()
        result = split(run,dest,seed,docs,originals,meta)
        report["results"][str(seed)] = dict(sources=len(meta["sources"]),
            totals={k:v["counts"]["all"] for k,v in result["arms"].items()},
            sha=core.sha(dest/"result.json"),effects=result["effects"])
        save(folder/"result.json",report)
        if any(e["any_new"]["tipped"] for e in result["effects"].values()):
            return "hold_new_tip"
        gc.collect()
        torch.cuda.empty_cache()
    return "student_hold_recorded"


if __name__=="__main__":
    root, = sys.argv[1:]
    torch.set_num_threads(2)
    Run(root,JOB,2100).execute(study)
