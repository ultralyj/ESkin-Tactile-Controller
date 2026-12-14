"""3.3.4-P1. Matched diagnostic for the utility of verified full-rate rescues.

Keep every frame of an episode on one side of a split. No privileged tensor,
teacher label other than the executed 14-D command, or case ID reaches the actor.
"""
from copy import deepcopy
import gc
import sys
from unittest.mock import patch

import numpy as np
import torch

from harbor.pointgoal import core, evaluation
from harbor.pointgoal.environment import limit_student_action
from harbor.pointgoal.student import new_student, validate_inputs
from . import brake
from .bounded_gate import authorized
from .bounded_points import audit_labels, STREAMS, evidence_hashes, verify_replay
from .capacity import reserve
from .evidence import HAZARDS, read, save
from .learn import load, save as save_weights
from .night import Run
from .point_demos import INPUTS, WIDTHS, unpack

VERSION = "3.3.4-P1"
SEEDS = (433101, 433202)
DEV = 4361203
STEPS = 2048
BATCH = 256
POLICIES = ("original", "augmented")
CONTROLS = ("previous", "zero")
FILES = ["point_probe.py", "bounded_points.py", "bounded_gate.py", "bounded_study.py",
         "point_set.py", "point_demos.py", "brake.py", "capacity.py", "night.py", "PLAN.md"]


def grouping(index, flags, count):
    """Masks are used for the dataset ablation and reporting only."""
    active = torch.zeros(count, dtype=torch.bool)
    offset = 0
    seen = set()
    if flags.shape != (count,) or flags.dtype != torch.bool:
        raise ValueError("Invalid servo labels")
    for row in index:
        n, mode = row["count"], row["mode"]
        key = row["seed"], row["source"]
        if (key in seen or offset != row["offset"] or mode not in (0, 2)
                or n != row["steps"] or n <= 0 or offset+n > count):
            raise ValueError("Repeated, incomplete or misaligned trajectory")
        seen.add(key)
        window = slice(offset, offset+n)
        active[window] = bool(mode)
        changed = int(flags[window].sum())
        if changed != row["changed_samples"] or bool(changed) != bool(mode):
            raise ValueError("Intervention flag mismatch")
        offset += n
    if offset != count or not active.any() or active.all():
        raise ValueError("Need original and verified rescues")
    return active


def dataset(root, name, pool, gate, labels):
    p = root/name
    summary, plan, index = [read(p/f"{s}.json") for s in ("summary", "plan", "index")]
    seed = read(root/pool/"spec.json")["seed"]
    permitted = sorted(r["source"] for r in labels if r["pool"] == pool and r["positive"])
    original = {row["source"] for j in range(3) for row in read(root/pool/f"floor-{j}.json")
                if row["clean_carry"]}
    if (read(root/(name+"-end.json")).get("result") != "student_50hz_verified"
            or summary["version"] != brake.VERSION or summary["test"] != "sealed"
            or summary["role"] != "offline_training_demonstrations"
            or summary["inputs"] != {k:list(v) for k,v in INPUTS.items()}
            or summary["columns"] != list(WIDTHS) or summary["stride"] != 1
            or summary["execution_hz"] != 50 or summary["scenes"] != len(index)
            or plan["admitted"] != permitted or plan["anchors"] != sorted(original)
            or any(r["gate"] != gate or r["seed"] != seed or r["pool"] != pool
                   or r["stream"] != STREAMS[pool] for r in (plan,summary))
            or summary["examples_sha"] != core.sha(p/"examples.pt")
            or summary["evidence"] != evidence_hashes(p)
            or summary["mask_sha"] != core.sha(p/"servo_changed.pt")):
        raise ValueError("Wrong data identity, role, cadence or action authorization")
    data, flags = load(p/"examples.pt"), load(p/"servo_changed.pt")
    if len(data) != summary["rows"] or int(flags.sum()) != summary["changed_samples"]:
        raise ValueError("Unexpected number of frames")
    scores = read(p/"ground.json")
    proofs = brake.proof(p/"ground.npz")
    if proofs != read(p/"brakes.json"):
        raise ValueError("Incorrect loss history")
    for row in index:
        j = row["source"]
        s = scores[j]
        if (row["seed"] != seed or s["source"] != j or not s["clean_carry"]
                or not s["success"] or (j not in permitted and j not in original)
                or row["mode"] != (2 if j in permitted else 0)):
            raise ValueError("Unverified, failed or unauthorized source")
    arrays = verify_replay(p,index)
    if not torch.equal(flags, audit_labels(data,index,arrays,proofs)):
        raise ValueError("Wrong time alignment")
    active = grouping(index,flags,len(data))
    unpack(data)
    info = dict(job=name,pool=pool,seed=seed,rows=len(data),original_rows=int((~active).sum()),
                scenes=len(index),active_scenes=sum(bool(r["mode"]) for r in index),
                changed=int(flags.sum()), data_sha=summary["examples_sha"],
                flags_sha=summary["mask_sha"],index_sha=core.sha(p/"index.json"))
    return data,index,flags,active,info


def split_batch(rows):
    *features, y = rows.split(WIDTHS, dim=1)
    x = {k:v.reshape(-1,*shape) for (k,shape),v in zip(INPUTS.items(),features,strict=True)}
    validate_inputs(x)
    return x,y


def fit(actor, data, seed, check, steps=STEPS, progress=None):
    """Same optimizer, schedule, raw output loss and uniform frame sampling as demos.imitate."""
    actor.train()
    rng = torch.Generator().manual_seed(seed)
    device = next(actor.parameters()).device
    opt = torch.optim.AdamW(actor.parameters(),lr=6e-4,weight_decay=1e-5)
    losses = []
    for i in range(steps):
        if i%32 == 0:
            check()
        ids = torch.randint(len(data),(BATCH,),generator=rng)
        x,y = split_batch(data.index_select(0,ids).to(device=device,dtype=torch.float32))
        pred = actor(x)
        if pred.shape != y.shape:
            raise ValueError("The student must issue fourteen commands")
        loss = (pred-y).square().mean()
        opt.param_groups[0]["lr"] = 6e-4*(1.-.9*i/steps)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if progress is not None:
            progress(i+1)
        losses.append(loss.detach())
    opt.zero_grad(set_to_none=True)
    values = torch.stack(losses)
    if not torch.isfinite(values).all() or any(not torch.isfinite(p).all() for p in actor.parameters()):
        raise ValueError("Non-finite student")
    actor.eval()
    return dict(batches=steps, batch=BATCH, n=len(data), start=float(values[:32].mean()),
                end=float(values[-32:].mean()),mean=float(values.mean()))


def errors(pred,target,previous,index,flags):
    """Weight scenes equally within each stratum. Do not mix rows across scenes."""
    if (pred.shape != target.shape or target.shape != previous.shape or pred.shape[1] != 14
            or not torch.isfinite(pred).all() or pred.abs().max()>1.00001):
        raise ValueError("Unexpected student action")
    error = pred-target
    metrics = torch.stack((error.square().mean(1),error.abs().mean(1),
                           error[:,:12].abs().mean(1),error[:,12].abs(),error[:,13].abs()),1)
    changed = (target-previous).abs().amax(1) > .02
    keys = ("mse","mae","arms_mae","speed_mae","turn_mae")
    result = {}
    for row in index:
        a,b = row["offset"],row["offset"]+row["count"]
        full = torch.ones(b-a,dtype=torch.bool)
        masks = {"all":full,"original" if not row["mode"] else "rescue":full,
                 "servo":flags[a:b],"nontrivial":changed[a:b],"onset":full & False}
        if row["mode"]:
            t = row["servo_start"]
            masks["onset"][t:min(t+25,b-a)] = True
        for k,mask in masks.items():
            if not mask.any():
                continue
            point = metrics[a:b][mask].mean(0)
            item = dict(source=row["source"],n=int(mask.sum()),**dict(zip(keys,point.tolist(),strict=True)))
            result.setdefault(k,[]).append(item)
    summary = {k:dict(frames=sum(s["n"] for s in rows),scenes=len(rows),
               **{v:float(np.mean([r[v] for r in rows])) for v in keys}) for k,rows in result.items()}
    return summary,result


@torch.inference_mode()
def predict(actor, key, data, index, flags, check):
    outputs = []
    device = next(actor.parameters()).device
    for i,rows in enumerate(data.split(512)):
        if i%16 == 0:
            check()
        x,y = split_batch(rows.to(device=device,dtype=torch.float32))
        if key == "previous":
            pred = x["proprio"][:,-14:]
        elif key == "zero":
            pred = torch.zeros_like(y)
        else:
            pred = actor(x)
        outputs.append(limit_student_action(pred.clamp(-1,1),x["cloud"]).cpu())
    x,y = split_batch(data.float())
    return errors(torch.cat(outputs),y,x["proprio"][:,-14:],index,flags)


def summarize(rows):
    if (len(rows)!=96 or [r["case"] for r in rows]!=list(range(96))
            or len({r["task"] for r in rows})!=3
            or any(sum(r["task"]==task for r in rows)!=32 for task in {r["task"] for r in rows})):
        raise ValueError("Incorrect ground batch")
    keys = ("success","success_5cm","clean_carry","grasp_lifted","dropped",*HAZARDS)
    def group(part):
        return dict(n=len(part),median_min_m=float(np.median([r["min_error_m"] for r in part])),
                    **{k:sum(r[k] for r in part) for k in keys})
    return dict(all=group(rows),tasks={k:group([r for r in rows if r["task"]==k])
                                    for k in sorted({r["task"] for r in rows})})


def compare(a,b):
    if [(r["case"],r["task"]) for r in a] != [(r["case"],r["task"]) for r in b]:
        raise ValueError("Unmatched student cases")
    def delta(key, left, right):
        return [v["case"] for u,v in zip(left,right,strict=True) if v[key] and not u[key]]
    added = {k:delta(k,a,b) for k in HAZARDS}
    loss,gain = delta("success",b,a),delta("success",a,b)
    clean_loss,clean_gain = delta("clean_carry",b,a),delta("clean_carry",a,b)
    return dict(hit_lost=loss,hit_gained=gain,clean_lost=clean_loss,clean_gained=clean_gain,new_events=added,
                passed=bool(clean_gain and gain and not (loss or clean_loss or any(added.values()))))


def ground(run,actor,env,folder,name,reference):
    class Checked:
        steps = 0
        def eval(self):
            return actor.eval()
        def __call__(self,obs):
            if self.steps%25 == 0:
                run.check()
            self.steps += 1
            validate_inputs(obs)
            return actor(obs)
    if env.auto_reset or env.role != "student" or env.num_actions != 14 or env.num_envs != 96:
        raise ValueError("Need a non-resetting sensor-only student")
    path = folder/(name+".npz")
    with patch.dict(evaluation.SEEDS,dev=DEV):
        rows = evaluation.evaluate(env, Checked(), "dev", replay=path)
    with np.load(path) as z:
        trace = {k:z[k] for k in ("steps","initial_error_m","initial_pose","error_m",
                    "box_pose_50hz","height_m","goal","rotation","start","armor_impulse_Ns",
                    "wrist_end_N","chassis_hit_50hz","dropped","tipped")}
        if (int(z["seed"])!=DEV or evaluation._score(trace,z["task"],"box")!=rows):
            raise ValueError("Ground scores cannot be reproduced")
        if reference is not None:
            with np.load(reference) as base:
                for k in ("initial_qpos","size","start","task","goal","rotation","scoring_points",
                          "scoring_goal","target_world","seed"):
                    np.testing.assert_array_equal(z[k],base[k],err_msg=k)
    save(path.with_suffix(".json"),rows)
    return rows


def probe(run,gate,train_job,other_job):
    root = run.root
    folder = root/run.name
    folder.mkdir()
    run.archive(FILES)
    run.status(stage="verify_training_sources")
    labels = authorized(root,gate)
    data,_,_,active,train = dataset(root,train_job,"batch00",gate,labels)
    other,index,flags,_,test = dataset(root,other_job,"additional01",gate,labels)
    if len({DEV,train["seed"],test["seed"]})!=3 or DEV in evaluation.SEEDS.values():
        raise ValueError("Seed leakage")
    plan = dict(version=VERSION,test="sealed",role="diagnostic_only",gate=gate,policy=POLICIES,
                off_source_role="unseen_by_student_used_in_teacher_screening",
                mode2="verified_action_clean_on_fresh_stream_not_paired_causal_gain",
                train=train,off_source=test,dev=DEV,training_seeds=SEEDS,updates=STEPS,batch=BATCH,
                point_model=core.digest(),input_names=list(INPUTS),score="paired_ground_no_search")
    save(folder/"protocol.json",plan)
    run.status(stage="student_setup",cases=96)
    with reserve():
        env,alg = core.build("student",96,SEEDS[0],train=False)
    fits = {}
    n = 0
    for i,seed in enumerate(SEEDS):
        if i:
            del actor,alg
            gc.collect()
            torch.cuda.empty_cache()
            alg = new_student(env,seed)
        actor = alg.get_policy()
        initial = deepcopy(actor.state_dict())
        for arm in POLICIES:
            key = f"{seed}-{arm}"
            run.status(stage="student_bc",current=key,completed=n)
            actor.load_state_dict(initial,strict=True)
            torch.manual_seed(seed)
            fit_data = data if arm=="augmented" else data[~active]
            def progress(done):
                run.state.update(supervised_updates=n+done,student_updates=n+done)
            stats = fit(actor,fit_data,seed,run.check,progress=progress)
            n+=STEPS
            path = folder/(key+".pt")
            # Bare state dict, compatible with pointgoal.core's BC load path.
            save_weights(path,actor.state_dict())
            saved = core.load(path)
            if any(not torch.equal(saved[k],v.cpu()) for k,v in actor.state_dict().items()):
                raise ValueError("Incorrectly stored student weights")
            actor.load_state_dict(saved,strict=True)
            fits[key] = dict(**stats,seed=seed,policy=arm,version=VERSION,sha=core.sha(path))
            save(folder/"fitted.json",fits)
            run.status(supervised_updates=n,student_updates=n,completed=n)
        del initial
    report = dict(plan=plan,fit=fits,ground={},offline={},supervised_updates=n,ppo_updates=0)
    for key in [*CONTROLS,*fits]:
        run.status(stage="student_offline",current=key)
        if key in fits:
            path=folder/(key+".pt")
            if core.sha(path)!=fits[key]["sha"]:
                raise ValueError("Student checkpoint mismatch")
            actor.load_state_dict(load(path),strict=True)
            actor.eval()
        overview,details = predict(actor,key,other,index,flags,run.check)
        report["offline"][key]=overview
        save(folder/f"{key}-offline.json",details)
        save(folder/"offline.json",report["offline"])
    rows = {}
    first=None
    for key in fits:
        run.status(stage="student_ground",current=key)
        actor.load_state_dict(load(folder/(key+".pt")),strict=True)
        actor.eval()
        rows[key] = ground(run,actor,env,folder,key,first)
        first = first or folder/(key+".npz")
        report["ground"][key]=summarize(rows[key])
        save(folder/"ground.json",report["ground"])
    report["paired"] = {str(seed):compare(*(rows[f"{seed}-{arm}"] for arm in POLICIES)) for seed in SEEDS}
    report["paired_gain"] = all(r["passed"] for r in report["paired"].values())
    save(folder/"result.json",report)
    return "student_probe_recorded"


if __name__ == "__main__":
    root,job,gate,train,other = sys.argv[1:]
    Run(root,job,2700).execute(probe,gate,train,other)
