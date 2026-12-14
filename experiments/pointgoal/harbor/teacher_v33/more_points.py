"""3.3.6-P4. New full-rate point demonstrations with an actual same-state control.

Only training sources that passed the 2+8 pairing can propose an intervention.
A fresh stream must also defeat all three F references. Unsuccessful sources,
including originally confirmed cases that no longer reach the trigger, remain
in the rejection ledger. No outcome or routing mask is part of the input.
"""
import gc
from pathlib import Path
import sys

import numpy as np
import torch

from harbor.pointgoal.core import sha
from harbor.pointgoal.environment import _sample_cases
from . import bounded_points as bp, brake, fast_gate, fast_pool, fork_air, panel
from .capacity import reserve
from .evidence import physical, read, save
from .learn import load, save as save_weights
from .night import Run
from .point_demos import INPUTS, WIDTH, WIDTHS, pack, select_rows
from .point_set import stats
from .turn import Window


VERSION = "3.3.6-P4.1"
# Keep the failed assembly in full01. Reproduce the whole source and sensor stream.
JOBS = {("full01b" if i==1 else f"full0{i}"):(name,8260400+i)
        for i,name in enumerate(fast_pool.TRAIN,1)}
FILES = list(dict.fromkeys(fast_pool.FILES+["fast_gate.py","turn_resume.py","bounded_points.py","more_points.py","point_set.py"]))


def fixed(root, job, table, gate):
    pool,stream = JOBS[job]
    seed = fast_pool.JOBS[pool][0]
    mask = [i for i,key in enumerate(table["info"]["sources"]) if key[0]==seed]
    positive = sorted(table["info"]["sources"][i][1] for i in mask if table["y"][i,1]==1)
    old = read(root/pool/"ground.json")
    base = [r["source"] for r in old if r["clean_carry"]]
    if (not base or not positive or len(set(base+positive))!=len(base)+len(positive)
            or table["info"]["by_job"][pool]["positive"]!=len(positive)
            or any(old[j]["success"] for j in positive) or seed==gate["seed"]):
        raise ValueError("No valid, disjoint clean and intervention sources")
    return dict(version=VERSION,role="paired_full_training",pool=pool,job=job,seed=seed,
                stream=stream,admitted=positive,anchors=base,columns=sorted(positive+base),
                test="sealed",gate=fast_gate.JOB,training_sha=gate["training_sha"],
                source=sha(fast_gate.archive(root,pool)/"result.json"),code=sha(Path(__file__)))


class Inputs(fork_air.Turns):
    def __init__(self,env,nets,columns):
        super().__init__(env,nets)
        self.first = torch.full_like(env.ids,-1)
        self.idx = env.ids.new_tensor(columns)
        self.data = torch.zeros((panel.H,len(columns),WIDTH-14),device=env.device,dtype=torch.float16)

    def capture(self,t,bank,c,active,old):
        self.first.masked_fill_(active & c.ready_mask & (self.first<0),t)
        obs = c.env.cached
        self.data[t].copy_(pack({k:obs[k].index_select(0,self.idx) for k in INPUTS}))
        super().capture(t,bank,c,active,old)


def repeated(run, dest, seed, ground, noise, static, start, collect):
    src, age, snap, history, feats, x, _ = start
    take = torch.as_tensor(collect,device=src.device)
    n = len(collect)
    if n<1 or 3*n>panel.N:
        raise ValueError("Empty or oversized paired comparison")
    run.status(stage="full_paired",n=n,lanes=3*n)
    with reserve():
        env, actor = panel._model(3*n,seed)
    ids = take[env.ids//3]
    mapped, at = src[ids],age[ids]
    snapshot = snap,history,feats,ids,mapped,at
    window = Window(env.ids)
    choices = torch.where(env.ids%3==2,2,0)
    suffix_inputs = torch.zeros((panel.H,n,WIDTH-14),device=env.device,dtype=torch.float16)
    def choose(c,obs,t):
        suffix_inputs[t].copy_(pack({k:obs[k][2::3] for k in INPUTS}))
        c.ready_mask = window.watch(c,obs)
        if not t:
            torch.testing.assert_close(window.x,x[ids],rtol=0,atol=panel.TOL)
            if not c.ready_mask.all() or not torch.equal(window.at,at) or not brake.permitted(window.x).all():
                raise ValueError("Incorrectly restored turn")
        elif c.ready_mask.any():
            raise ValueError("Repeated action")
        return choices
    with brake.controller():
        suffix,cost = panel._roll(env,actor,noise,run.check,saved=snapshot,choose=choose)
        if env.p.history_t.any():
            raise ValueError("Physics capacity exceeded")
        all_src,starts = mapped.cpu().numpy(),at.cpu().numpy()
        first = suffix["applied_action_50hz"][0].reshape(n,3,14)
        ref = ground["applied_action_50hz"][starts[::3],all_src[::3]]
        mismatch = float(np.abs(first[:,:2]-ref[:,None]).max())
        if not np.isfinite(mismatch) or mismatch>panel.TOL:
            raise ValueError("Original action could not be repeated")
        merged = panel.splice(ground,suffix,all_src,starts)
        rows = panel._score_save(dest/"matched",merged,static,all_src,starts)
    original = read(dest/"original.json")
    checks = brake.proof(dest/"matched.npz")
    steps = merged["done"].argmax(0)+1
    proof = []
    for i in range(n):
        f,y = 3*i,3*i+2
        if checks[f] or checks[f+1]:
            raise ValueError("Unexpected control shutdown")
        effect = physical(merged["ctrl"],merged["qpos"],starts,steps,all_src,f,y,
                          env.p.arm_q,merged["delta"])
        proof.append(fork_air.result(original[all_src[y]],*rows[f:f+3],effect,checks[y]))
    save(dest/"evidence.json",proof)
    return merged,suffix_inputs.cpu(),proof,cost,mismatch


def collect_inputs(run,dest,spec):
    seed = spec["seed"]
    columns = spec["columns"]
    nets,_ = fast_pool.models(run.root/"fit04","cuda")
    run.status(stage="full_ground",n=len(columns),lanes=panel.N,seed=seed)
    with reserve():
        env,actor = panel._model(panel.N,seed)
    rng = torch.Generator(device=env.device).manual_seed(seed)
    cases = _sample_cases(torch.ones_like(env.ids),"box",rng,"train")
    noise = panel.clouds(cases[0],spec["stream"])
    static = panel._start(env,seed,cases)
    reference = load(run.root/spec["pool"]/"state.pt")["static"]
    for k,v in static.items():
        torch.testing.assert_close(v.cpu(),reference[k],rtol=0,atol=0)
    turns = Inputs(env,nets,columns)
    with brake.controller():
        ground,cost = panel._roll(env,actor,noise,run.check,collector=turns)
        start = turns.finish()
        if env.p.history_t.any() or not brake.permitted(start[5]).all():
            raise ValueError("Failed first ground pass")
        originals = panel._score_save(dest/"original",ground,static,np.arange(panel.N),np.zeros(panel.N,int))
        if any(r["changed"] or r["requested"] for r in originals):
            raise ValueError("Incorrect reference")
    inputs,first = turns.data.cpu(),turns.first.tolist()
    del actor,env,nets,turns
    gc.collect()
    torch.cuda.empty_cache()
    return ground,cost,noise,static,start,inputs,first


def merge(ground,merged,inputs,later,columns,src,ages):
    """Keep exactly the F prefix and the actually executed candidate continuation."""
    if len(src)!=len(set(src)) or len(src)!=len(ages) or len(src)!=later.shape[1]:
        raise ValueError("Repeated or unmatched source")
    for i,(j,t) in enumerate(zip(src,ages,strict=True)):
        col = columns.index(j)
        if not 0<t<len(inputs) or not torch.equal(inputs[t,col],later[0,i]):
            raise ValueError("Student observations changed at the splice")
        for key in ground:
            if not np.array_equal(ground[key][:t,j],merged[key][:t,3*i+2]):
                raise ValueError("Prefix changed before the intervention")
            ground[key][t:,j] = merged[key][t:,3*i+2]
        inputs[t:,col] = later[:len(inputs)-t,i]


def assembled_scores(dest, trace, static):
    # The merged trajectory must use the very same sustained-loss audit as both
    # source rollouts. The standard panel audit forbids all changes of speed.
    with brake.controller():
        return panel._score_save(dest/"ground",trace,static,np.arange(panel.N),np.zeros(panel.N,int))


def approved(spec, evidence, base, branch):
    pairs = {r["source"]:r for r in evidence}
    admitted = set(spec["admitted"])
    if not set(pairs)<=admitted or len(pairs)!=len(evidence):
        raise ValueError("Unexpected active sources")
    yes,no = [],[]
    for j in spec["columns"]:
        if j not in admitted:
            if base[j]["clean_carry"] and branch[j]["clean_carry"]:
                yes.append(j)
            else:
                no.append(dict(source=j,reason="original_not_clean"))
        elif j not in pairs:
            no.append(dict(source=j,reason="not_triggered"))
        elif not pairs[j]["gain"] or pairs[j]["disagreement"] or not branch[j]["clean_carry"]:
            no.append(dict(source=j,reason="no_repeated_effect"))
        else:
            yes.append(j)
    return yes,no


@torch.inference_mode()
def collect(run):
    root = run.root
    run.status(stage="verify_full_training")
    table,gate = fast_gate.authorized(root)
    spec = fixed(root,run.name,table,gate)
    for job in list(JOBS)[:list(JOBS).index(run.name)]:
        if (read(root/(job+"-end.json"))["result"]!="verified_paired_demos"
                or read(root/job/"plan.json")!=fixed(root,job,table,gate)):
            raise ValueError("Earlier source changed or failed")
    dest = root/run.name
    dest.mkdir()
    run.archive(FILES)
    save(dest/"plan.json",spec)
    run.check()
    trace,cost,noise,static,state,inputs,first = collect_inputs(run,dest,spec)
    keep = [i for i,j in enumerate(state[0].tolist()) if j in spec["admitted"]]
    src,ages = (values[keep].tolist() for values in state[:2])
    save(dest/"chosen.json",dict(source=src,age=ages))
    with fast_gate.recovery.alignment(dest):
        matched,actions,proof,extra,err = repeated(run,dest,spec["seed"],trace,noise,static,state,keep)
    run.check()
    if any("tipped" in row["any_new_events"] for row in proof):
        return "full_active_tip"
    columns = spec["columns"]
    merge(trace,matched,inputs,actions,columns,src,ages)
    del matched,actions,noise,state
    scores = assembled_scores(dest,trace,static)
    original = read(dest/"original.json")
    usable,rejected = approved(spec,proof,original,scores)
    checks = brake.proof(dest/"ground.npz")
    if any(checks[j] or scores[j]["tipped"] for j in usable):
        raise ValueError("Unsafe or stopped candidate")
    save(dest/"brakes.json",checks)
    selected = [columns.index(j) for j in usable]
    plan = [2 if j in spec["admitted"] else 0 for j in range(panel.N)]
    data,meta,remainder = select_rows(scores,trace,usable,plan,inputs[:,selected],first,stride=1)
    if remainder or len(meta)+len(rejected)!=len(columns):
        raise ValueError("Unmatched accepted or rejected sources")
    for row in meta:
        row.update(seed=spec["seed"],turn=ages[src.index(row["source"])] if row["mode"] else None)
    save(dest/"index.json",meta)
    flags = bp.audit_labels(data,meta,trace,checks)
    save_weights(dest/"examples.pt",data)
    save_weights(dest/"servo_changed.pt",flags)
    run.check()
    restored = load(dest/"examples.pt")
    replay = bp.verify_replay(dest,meta)
    if (not torch.equal(data,restored) or not torch.equal(flags,load(dest/"servo_changed.pt"))
            or not torch.equal(flags,bp.audit_labels(restored,meta,replay,checks))):
        raise ValueError("Full demonstration files or times changed")
    hashes = {p.name:sha(p) for p in dest.iterdir() if p.is_file()}
    result = dict(**spec,observed=src,accepted=usable,rejected=rejected,rows=len(data),steps=cost+extra,
                  scenes=len(meta),active_scenes=sum(bool(r["mode"]) for r in meta),changed_samples=int(flags.sum()),
                  command_max=err,inputs=INPUTS,layout=WIDTHS,evidence=hashes,execution_hz=50,
                  student_updates=0,supervised_updates=0,ppo_updates=0,**stats(restored,flags))
    save(dest/"summary.json",result)
    run.status(trajectories=len(meta),active_scenes=result["active_scenes"],rows=len(data),changed=int(flags.sum()))
    return "verified_paired_demos"


if __name__=="__main__":
    root,job = sys.argv[1:]
    Run(root,job,1800).execute(collect)
