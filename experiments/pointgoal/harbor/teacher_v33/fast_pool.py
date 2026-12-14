"""3.3.6. Measure effective sampling from the first eligible turn.

Every source gets its own first turn observation and its true remaining time.
Only the continuation is repeated. Every F, Frepeat, treatment triple shares
its initial observation, time, physical state, history and future point stream.
"""
import gc
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

from harbor.pointgoal.core import sha
from harbor.pointgoal.environment import _sample_cases
from . import brake, bounded_study as paired, panel
from .bounded_gate import authorized, paired_win
from .bounded_rank import FILES as SELECTOR_FILES, models
from .capacity import reserve
from .evidence import HAZARDS, MIN_TRAIN, MIN_VALID, physical, read, save
from .fork_air import Turns
from .lift_prefix import Capture
from .night import Run
from .stress import SurfaceStreams
from .turn import NAMES, Window
from .turn_check import score_decisions


VERSION = "3.3.6-D1"
JOBS = {"speed01":(431303,740000), "more01":(4535101,741000),
        "more02":(4535201,742000),"more03":(4535301,743000),"more04":(4535401,744000),
        "verify06":(4536101,750000)}
TRAIN = tuple(k for k in JOBS if k.startswith("more"))
FILES = SELECTOR_FILES+["fork_air.py","fast_pool.py","lift_prefix.py","point_demos.py"]
REFERENCE_RATE = 72.6


def hashes():
    return {k:sha(Path(__file__).with_name(k)) for k in FILES if k.endswith(".py")}


def role(job):
    if job not in JOBS:
        raise ValueError("Unexpected turn-sampling job")
    return "benchmark_only" if job=="speed01" else "train" if job in TRAIN else "verification"


def check_earlier(root,name):
    """No fitting on the repeated benchmark. Never proceed past an earlier incident."""
    for key in list(JOBS)[:list(JOBS).index(name)]:
        state=read(root/(key+"-end.json"))
        r=read(root/key/"result.json")
        if (state.get("result")!="turn_sources_checked" or r["role"]!=role(key)
                or r["new_tips"] or r["hashes"]!=hashes()
                or r["seed"]!=JOBS[key][0] or r["stream"]!=JOBS[key][1]):
            raise ValueError("Incompatible, incomplete or unsafe measured data")
        if key=="speed01" and (r["rate_per_hour"]<=REFERENCE_RATE or len(r["positive"])<MIN_TRAIN):
            raise ValueError("No sufficient efficiency gain in the repeated pool")


def ground(run,dest,seed,split,nets):
    run.status(stage="fast_ground",seed=seed,lanes=panel.N)
    with reserve():
        env,actor=panel._model(panel.N,seed)
    rng=torch.Generator(device=env.device).manual_seed(seed)
    cases=_sample_cases(torch.ones_like(env.ids),"box",rng,split)
    noise=panel.clouds(cases[0],seed+1)
    static=panel._start(env,seed,cases)
    if run.name=="speed01":
        base=panel.load(run.root/"batch00"/"static.pt")
        for k in ("size","goal","rotation","start","initial_qpos","scoring_goal","scoring_points"):
            torch.testing.assert_close(static[k].cpu(),base[k],rtol=0,atol=0)
    turns=(Capture if split=="train" else Turns)(env,nets)
    with brake.controller():
        prefix,cost=panel._roll(env,actor,noise,run.check,collector=turns)
        src,age,snap,history,features,x,choices=turns.finish()
        if env.p.history_t.any() or not brake.permitted(x).all():
            raise ValueError("Invalid ground step or unverified decision")
        group=dict(source=src.cpu(),age=age.cpu(),x=x.cpu(),observed=choices.cpu(),names=NAMES)
        panel._save(dest/"turns.pt",group)
        panel._save(dest/"state.pt",dict(source=src.cpu(),age=age.cpu(),
             snapshot={k:v.cpu() for k,v in snap.data.items()},history=history.cpu(),features=features.cpu(),
             static={k:v.cpu() for k,v in static.items()}))
        base=panel._score_save(dest/"ground",prefix,static,np.arange(panel.N),np.zeros(panel.N,int))
    if any(r["changed"] or r["requested"] for r in base):
        raise ValueError("Original teacher changed")
    if split=="train":
        n_lift,n_frames=turns.export(dest,prefix,seed,role(run.name))
        run.status(lift_prefixes=n_lift,lift_frames=n_frames)
    return SimpleNamespace(src=src,age=age,snap=snap,history=history,features=features,x=x,
                opportunities=int((turns.times>=0).sum()),noise=noise,static=static,
                prefix=prefix,base=base,cost=cost,seed=seed)


def snapshot(group,idx):
    return group.snap,group.history,group.features,idx,group.src[idx],group.age[idx]


def restored(c,obs,window,group,idx):
    if not window.watch(c,obs).all() or not torch.equal(window.at,group.age[idx]):
        raise ValueError("Inexact intervention time")
    torch.testing.assert_close(window.x,group.x[idx],rtol=0,atol=panel.TOL)
    if not brake.permitted(window.x).all():
        raise ValueError("Changed action range on restoration")
    c.ready_mask=torch.ones_like(c.used)


def verify_start(run,dest,g):
    n=len(g.src)
    run.status(stage="turn_restoration",lanes=n)
    with reserve():
        env,actor=panel._model(n,g.seed)
    ids=env.ids
    window=Window(ids)
    def select(c,obs,i):
        if not i:
            restored(c,obs,window,g,ids)
        return None
    with brake.controller():
        trace,cost=panel._roll(env,actor,g.noise,run.check,saved=snapshot(g,ids),choose=select,verify=True)
    if env.p.history_t.any():
        raise ValueError("Invalid physics in original-stream verification")
    src,age=g.src.cpu().numpy(),g.age.cpu().numpy()
    checks=[]
    steps=g.prefix["done"].argmax(0)+1
    for k,(col,t) in enumerate(zip(src,age,strict=True)):
        horizon=min(50,int(steps[col]-t))
        if horizon<1:
            raise ValueError("Decision outside the episode")
        def error(key,length):
            return float(np.max(np.abs(trace[key][:length,k]-g.prefix[key][t:t+length,col])))
        checks.append(dict(source=int(col),horizon=horizon,command=error("applied_action_50hz",1),
                           ctrl=error("ctrl",1),first_qpos=error("qpos",1),qpos=error("qpos",horizon),
                           box=error("box_pose_50hz",horizon)))
    save(dest/"restore.json",checks)
    command=max(r["command"] for r in checks)
    servo=max(r["ctrl"] for r in checks)
    if command>panel.TOL or servo>1e-5:
        raise ValueError("Original point stream command or servo failed to reproduce")
    return dict(n=n,command=command,servo=servo,simulated_steps=cost,
                max_qpos_first=max(r["first_qpos"] for r in checks),
                qpos_p95=float(np.percentile([r["qpos"] for r in checks],95)))


def block(run,dest,g,indices,reps,seed):
    n=len(indices)*reps*3
    with reserve():
        env,actor=panel._model(n,g.seed)
    idx=env.ids.new_tensor(indices).repeat_interleave(reps*3)
    src=g.src[idx]
    age=g.age[idx]
    streams=SurfaceStreams(SimpleNamespace(env=env,static=g.static),src[::3],3,seed)
    window=Window(env.ids)
    choices=torch.where(env.ids%3==2,2,0)
    def select(c,obs,i):
        if not i:
            restored(c,obs,window,g,idx)
            window.choices=choices
        else:
            c.ready_mask=window.watch(c,obs)
        return choices
    with brake.controller():
        suffix,cost=panel._roll(env,actor,streams,run.check,saved=snapshot(g,idx),choose=select)
        if env.p.history_t.any():
            raise ValueError("Invalid continuation")
        columns,times=src.cpu().numpy(),age.cpu().numpy()
        commands=suffix["applied_action_50hz"][0].reshape(-1,3,14)[:,:2]
        ref=g.prefix["applied_action_50hz"][times[::3],columns[::3]]
        mismatch=float(np.abs(commands-ref[:,None]).max())
        if not np.isfinite(mismatch) or mismatch>panel.TOL:
            raise ValueError(f"Restored F command error {mismatch}")
        merged=panel.splice(g.prefix,suffix,columns,times)
        scores=panel._score_save(dest,merged,g.static,columns,times)
    decision=score_decisions(dest,window,n,3)
    proof=brake.proof(dest.with_suffix(".npz"))
    ends=merged["done"].argmax(0)+1
    rows=[]
    for i,index in enumerate(indices):
        source=int(columns[i*3*reps])
        trials=[]
        for j in range(reps):
            seq=i*reps+j
            f=seq*3
            y=f+2
            if decision[seq]!=[0,0,2] or proof[f] or proof[f+1]:
                raise ValueError("Incorrect intervention or nonzero control")
            effect=physical(merged["ctrl"],merged["qpos"],times,ends,columns,f,y,
                            env.p.arm_q,merged["delta"])
            t=paired.info(*scores[f:f+3],2,effect,proof[y])
            reference,other,action=scores[f:f+3]
            t.update(file=dest.name+".npz",lane=y,stream=seed,draw=j,stream_row=seq,
                     repeat_loss=bool((other["clean_carry"] and not action["clean_carry"])
                                or (other["success"] and not action["success"])),
                     repeat_events=[k for k in HAZARDS if action[k] and not other[k]],
                     original_events=[k for k in HAZARDS if action[k] and not g.base[source][k]])
            trials.append(t)
        rows.append(dict(source=source,index=index,age=int(times[i*3*reps]),trials=trials))
    return rows,cost,mismatch


def risk(y):
    return bool(y["lost"] or y["repeat_loss"] or y["new_events"] or y["repeat_events"])


def new_tips(rows):
    return sorted({r["source"] for r in rows for y in r["trials"] if
                "tipped" in (y["new_events"]+y["repeat_events"]+y["original_events"])})


def roll(run,dest,g,ids,reps,stream,tag):
    chunk=panel.N//(3*reps)
    rows=[]
    steps=0
    mx=0.
    for start in range(0,len(ids),chunk):
        indices=ids[start:start+chunk]
        seed=stream+start//chunk
        run.status(stage="turn_"+tag,seed=g.seed,block=start,n=len(ids),repetitions=reps,
                   lanes=len(indices)*reps*3,stream=seed)
        sample,cost,error=block(run,dest/f"{tag}-{start}",g,indices,reps,seed)
        steps+=cost
        mx=max(error,mx)
        rows.extend(sample)
        save(dest/f"{tag}.json",rows)
        gc.collect()
        torch.cuda.empty_cache()
        if new_tips(sample):
            break
    if not rows:
        save(dest/f"{tag}.json",[])
    return rows,steps,mx


def confirmed(row,count):
    return paired_win(row,count) and not any(risk(t) for t in row["trials"])


def good_train(row,base):
    return (not base[row["source"]]["success"] and len(row["trials"])==8
            and sum(y["win"] for y in row["trials"])>=6
            and all(y["actual"] and not (risk(y) or y["sham"] or y["original_events"]
                                          or y["base_hit"] or y["control"])
                    for y in row["trials"]))


def sources(rows,base,validation):
    return [r["index"] for r in rows if confirmed(r,2) and (validation or
            (not base[r["source"]]["success"] and not any(y["original_events"] for y in r["trials"])))]


def confirm_report(rows,base,selected):
    if not rows or [r["index"] for r in rows]!=selected:
        raise ValueError("Changed selection in independent confirmation")
    gains=[]
    harmed=[]
    no_effect=[]
    clean=[]
    failures=[]
    for r in rows:
        original=base[r["source"]]
        if confirmed(r,2) and not original["success"]:
            gains.append(r["source"])
        else:
            failures.append(r["source"])
        if any(risk(z) or z["original_events"] or (original["success"] and not z["hit"])
               or (original["clean_carry"] and not z["outcome"]) for z in r["trials"]):
            harmed.append(r["source"])
        if any(not z["actual"] for z in r["trials"]):
            no_effect.append(r["source"])
    remaining=sum(e["clean_carry"] for e in base if e["source"] not in {r["source"] for r in rows})
    for j in range(2):
        old=remaining+sum(r["trials"][j]["reference"] for r in rows)
        new=remaining+sum(r["trials"][j]["outcome"] for r in rows)
        clean.append([old,new])
    passed=(len(gains)>=MIN_VALID and not (harmed or no_effect or failures)
            and all(b-a>=MIN_VALID for a,b in clean))
    return dict(n=len(base),selected=len(selected),gains=gains,unconfirmed=failures,harmed=harmed,
                inactive=no_effect,clean=clean,passed=passed)


@torch.inference_mode()
def sample(run,validation=False):
    name=run.name
    seed,stream=JOBS[name]
    if validation!=(role(name)=="verification"):
        raise ValueError("Incorrect sampling role")
    check_earlier(run.root,name)
    authorized(run.root,"gate04")
    nets,fit=models(run.root/"fit04","cuda")
    dest=run.root/name
    dest.mkdir()
    run.archive(FILES+(["fast_gate.py"] if validation else []))
    split="dev" if validation else "train"
    spec=dict(version=VERSION,job=name,seed=seed,stream=stream,role=role(name),split=split,
              baseline_selector_hash=[v["sha"] for v in fit["results"].values()],
              hashes=hashes(),surface=seed+1,reset=seed+2,n=panel.N,action=2,test="sealed")
    save(dest/"protocol.json",spec)
    g=ground(run,dest,seed,split,nets)
    gc.collect()
    torch.cuda.empty_cache()
    verify=verify_start(run,dest,g)
    report=dict(**spec,restore=verify,opportunities=g.opportunities,candidates=len(g.src),
                original_clean=sum(r["clean_carry"] for r in g.base),passed=False if validation else None,ppo_updates=0,
                supervised_updates=0,steps=g.cost+verify["simulated_steps"],new_tips=[],positive=[])
    del g.noise
    gc.collect()
    torch.cuda.empty_cache()
    def finish(reason):
        evidence={f.name:sha(f) for f in dest.iterdir() if f.is_file() and f.suffix in (".pt",".json",".npz")
                  and f.name!="result.json"}
        duration=time.time()-run.state["start"]
        report.update(seconds=duration,rate_per_hour=len(report["positive"])*3600/duration,evidence=evidence)
        save(dest/"result.json",report)
        return reason
    def phase(ids,reps,random_seed,tag):
        rows,cost,err=roll(run,dest,g,ids,reps,random_seed,tag)
        report["steps"]+=cost
        report[tag]=dict(n=len(rows),draws=reps,commands_max=err,
            wins=sum(y["win"] for r in rows for y in r["trials"]),
            actual=sum(y["actual"] for r in rows for y in r["trials"]),
            harmed=sorted({r["source"] for r in rows if any(risk(y) for y in r["trials"])}))
        report["new_tips"]=new_tips(rows)
        return rows
    screen=phase(list(range(len(g.src))),2,stream,"screen")
    if report["new_tips"]:
        return finish("turn_new_tip")
    eligible=sources(screen,g.base,validation)
    stress=phase(eligible,8,stream+100,"stress")
    if report["new_tips"]:
        return finish("turn_new_tip")
    if not validation:
        report["positive"]=[r["index"] for r in stress if good_train(r,g.base)]
        report["perfect"]=[r["index"] for r in stress if r["index"] in report["positive"] and confirmed(r,8)]
        return finish("turn_sources_checked")
    picks=[r["index"] for r in stress if confirmed(r,8)]
    if len(picks)<MIN_VALID:
        return finish("turn_action_rejected")
    plan=dict(indices=picks,seed=stream+200,screen=sha(dest/"screen.json"),stress=sha(dest/"stress.json"))
    save(dest/"frozen.json",plan)
    confirm=phase(picks,2,stream+200,"confirm")
    if report["new_tips"]:
        return finish("turn_new_tip")
    if read(dest/"frozen.json")!=plan:
        raise ValueError("Selection changed before independent confirmation")
    result=confirm_report(confirm,g.base,picks)
    report.update(confirmation=result,passed=result["passed"])
    return finish("turn_action_verified" if result["passed"] else "turn_action_rejected")


if __name__ == "__main__":
    root,job=sys.argv[1:]
    if job=="verify06":
        raise ValueError("Use the registered validation entry point")
    Run(root,job,2400).execute(sample)
