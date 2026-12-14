"""3.3.5-D1. Ground-start paired investigation of a point-only drop alarm on F.

The treatment can only begin at the very first measured alarm. Any earlier
contact belongs to all continuations. No scoring signal influences the decision.
"""
import gc
from pathlib import Path
import sys

import numpy as np
import torch

from harbor.pointgoal.core import sha
from harbor.pointgoal.environment import _sample_cases
from harbor.pointgoal_v3.bank import Snapshot
from . import fall_exit as monitor, panel
from .capacity import reserve
from .evidence import HAZARDS, read, save
from .night import Run


JOBS = {"fall01":(431303,"batch00"),"fall02":(432303,"additional01"),
        "fall03":(4534101,None),"fall04":(4534201,None)}
FILES = monitor.FILES+["fall_fault.py","fall_panel.py"]
CHUNK = panel.N//3


def hashes():
    return {file:sha(Path(__file__).with_name(file)) for file in FILES if file.endswith(".py")}


def permitted(root,name,regression):
    end=read(root/(regression+"-end.json"))
    result=read(root/regression/"result.json")
    controller=read(root/"source"/regression/"hashes.json")
    values=hashes()
    if (end.get("result")!="exit_regression_passed" or not result["passed"]
            or result["version"]!=monitor.VERSION
            or any(controller.get(k)!=v for k,v in values.items() if k!="fall_panel.py")):
        raise ValueError("Missing or changed fault test")
    previous=[]
    for job in list(JOBS)[:list(JOBS).index(name)]:
        done=read(root/(job+"-end.json"))
        prev=read(root/job/"result.json")
        if (prev["spec"]["hashes"]!=values or prev["spec"]["regression"]!=regression
                or prev["spec"]["seed"]!=JOBS[job][0] or prev["events"]["tipped"]["added"]
                or done.get("result")!="exit_panel_recorded"):
            raise ValueError("Missing, changed or unsafe preceding trial")
        previous.append(prev)
    if JOBS[name][1] is None:
        if (any(a["loss"] or a["new_drop"] or any(v["added"] for v in a["events"].values()) for a in previous)
                or sum(a["prevented_sources"] for a in previous[:2])<3
                or any(a["travel_m"]["exit"]>=a["travel_m"]["F"] for a in previous[:2])):
            raise ValueError("Training panels do not support independent extension")
    return values


class Collect:
    def __init__(self,ids):
        self.ids=ids
        self.alarm=monitor.Alarm(ids)
        self.height=torch.zeros((panel.H,len(ids),2),device=ids.device)
        self.parts=[]

    def capture(self,t,bank,c,active,old):
        z=monitor.minima(c.env.get_observations()["cloud"])
        self.height[t].copy_(z)
        now=self.alarm.update(z) & active
        selected=self.ids[now]
        if len(selected):
            self.parts.append((selected,torch.full_like(selected,t),bank.save(selected),
                               old[selected],c.history[selected]))

    def finish(self):
        if not self.parts or self.alarm.invalid.any():
            raise ValueError("No alarm or invalid point stream")
        parts=tuple(zip(*self.parts,strict=True))
        src,age=torch.cat(parts[0]),torch.cat(parts[1])
        if len(src)!=len(src.unique()) or (age<monitor.ARM_TICKS+monitor.FALL_TICKS-1).any():
            raise ValueError("Noncausal or repeated point alarm")
        return (src,age,Snapshot.cat(parts[2]),torch.cat(parts[3]),torch.cat(parts[4]),
                self.height.cpu().numpy())


def comparison(ref,f,r,y,cert,event_times):
    if (len({e["source"] for e in (ref,f,r,y)})!=1
            or any(e["changed"] or e["requested"] for e in (ref,f,r)) or not cert["activated"]):
        raise ValueError("Unexpected original or missing exit")
    controls = ref,f,r
    def any_lost(k):
        return any(v[k] for v in controls) and not y[k]
    def added(k):
        return not all(v[k] for v in controls) and y[k]
    def prevented(k):
        return all(v[k] for v in controls) and not y[k]
    def before(k):
        return bool(y["changed"] and cert["effect"] is not None
                    and cert["effect"]<min(event_times[k]))
    return dict(source=ref["source"],alarm=cert["alarm"],drift=cert["drift"],
           actual=bool(y["changed"]),stopped=bool(cert["stopped_steps"]),
           guard=bool(cert["guard_steps"]),remains=cert["final_command"]>1e-6,
           original_hit=ref["success"],original_drop=ref["dropped"],
           loss=any_lost("clean_carry") or any_lost("success"),
           effect=cert["effect"],event_times=event_times,added=[k for k in HAZARDS if added(k)],
           prevented=[k for k in HAZARDS if prevented(k) and before(k)],
           unconfirmed=[k for k in HAZARDS if prevented(k) and not before(k)],
           new_drop=added("dropped"),change_drop=y["dropped"]!=ref["dropped"],
           ambiguous=[k for k in (*HAZARDS,"dropped","success","clean_carry")
                      if len({v[k] for v in controls})>1])


def event_frames(trace,steps,index):
    names={"wrist":"wrist_end_N","chassis":"chassis_hit_50hz","tipped":"tipped"}
    events={}
    for key,name in names.items():
        ids=np.flatnonzero(trace[name][:steps[index],index]>0)
        events[key]=int(ids[0]) if len(ids) else None
    return events


def travel(q,steps,j,when):
    if not 0<when<steps[j]:
        raise ValueError("Alarm outside of the original episode")
    return float(np.linalg.norm(np.diff(q[when-1:steps[j],j,:2],axis=0),axis=1).sum())


def summarize(originals,proofs,post):
    ids = [r["source"] for r in proofs]
    if (not ids or len(set(ids))!=len(ids) or ids!=[r["source"] for r in post]
            or len(originals)!=panel.N):
        raise ValueError("Misaligned ground transactions")
    actual=list(originals)
    for j,y in zip(ids,post,strict=True):
        actual[j]=y
    def metrics(rows):
        return {k:sum(bool(r[k]) for r in rows) for k in ("success","clean_carry","dropped",*HAZARDS)}
    def sources(flag):
        return sorted(r["source"] for r in proofs if r[flag])
    events={k:{field:sorted(p["source"] for p in proofs if k in p[field])
               for field in ("added","prevented","unconfirmed")} for k in HAZARDS}
    distances = {key:float(np.median([r["travel_m"][key] for r in proofs]))
                 for key in ("original","F","Frepeat","exit")}
    return dict(n=panel.N,alarms=len(proofs),original=metrics(originals),exit=metrics(actual),
                actual=len(sources("actual")),ever_stopped=len(sources("stopped")),
                terminal_nonzero=len(sources("remains")),guard=len(sources("guard")),
                alarm_without_original_drop=sum(not r["original_drop"] for r in proofs),
                original_hit=sources("original_hit"),loss=sources("loss"),new_drop=sources("new_drop"),
                change_drop=sources("change_drop"),events=events,ambiguous=sources("ambiguous"),
                prevented_sources=len(sources("prevented")),travel_m=distances,
                drift_max=max(r["drift"] for r in proofs))


@torch.inference_mode()
def continuations(run,dest,seed,static,noise,prefix,originals,group,first):
    src,age,snap,hist,features,sensor=group
    sl=slice(first,first+CHUNK)
    n=len(src[sl])
    run.status(stage="exit_continuations",block=first,alarms=len(src),lanes=3*n)
    with reserve():
        env,actor=panel._model(3*n,seed)
    ids=env.ids//3+first
    active=env.ids%3==2
    cols,when=src[ids],age[ids]
    saved=(snap,hist,features,ids,cols,when)
    a=cols.cpu().numpy()
    t=when.cpu().numpy()
    heights=sensor[:,a].copy()
    z=torch.zeros((panel.H,3*n,2),device=ids.device)
    def policy(c,obs,i):
        signal=monitor.minima(obs["cloud"])
        z[i].copy_(signal)
        if i==0:
            c.stop_now=active
        return None
    out=dest/f"exit-{first}"
    with monitor.controller(restored=True):
        suffix,cost=panel._roll(env,actor,noise,run.check,saved=saved,choose=policy)
        if env.p.history_t.any():
            raise ValueError("Insufficient simulation scratch")
        observed=z.cpu().numpy()
        np.testing.assert_array_equal(observed[0],heights[t,np.arange(len(ids))])
        for j,at in enumerate(t):
            heights[at:,j]=observed[:panel.H-at,j]
        commands=suffix["applied_action_50hz"][0].reshape(n,3,14)
        reference=prefix["applied_action_50hz"][t[::3],a[::3]]
        mismatch=float(np.abs(commands[:,:2]-reference[:,None]).max())
        if not np.isfinite(mismatch) or mismatch>panel.TOL:
            raise ValueError(f"Original command reproduction error {mismatch}")
        controls=suffix["ctrl"][0].reshape(n,3,-1)[:,:2]
        original_ctrl=prefix["ctrl"][t[::3],a[::3]]
        servo_error=float(np.abs(controls-original_ctrl[:,None]).max())
        if not np.isfinite(servo_error) or servo_error>1e-5:
            raise ValueError(f"Original servo reproduction error {servo_error}")
        merged=panel.splice(prefix,suffix,a,t)
        scores=panel._score_save(out,merged,static,a,t)
    np.save(out.with_suffix(".npy"),heights,allow_pickle=False)
    certs=monitor.certify(out.with_suffix(".npz"),heights,active.cpu().numpy(),np.zeros_like(t))
    save(dest/f"exit-{first}-audit.json",certs)
    rows=[]
    end=merged["done"].argmax(0)+1
    baseline_end=prefix["done"].argmax(0)+1
    for j in range(0,len(ids),3):
        ref=originals[a[j]]
        events=[event_frames(prefix,baseline_end,a[j]),event_frames(merged,end,j),
                event_frames(merged,end,j+1)]
        event_times={key:[r[key] for r in events] for key in HAZARDS}
        row=comparison(ref,*scores[j:j+3],certs[j+2],event_times)
        if certs[j+2]["alarm"]!=t[j]:
            raise ValueError("Wrong activation time")
        distances={label:travel(merged["qpos"],end,j+k,t[j])
                   for k,label in enumerate(("F","Frepeat","exit"))}
        distances["original"]=travel(prefix["qpos"],baseline_end,a[j],t[j])
        row.update(travel_m=distances,file=out.name,lane=j+2,servo_error_batch=servo_error)
        rows.append(row)
    return rows,scores[2::3],cost,mismatch


@torch.inference_mode()
def execute(run,regression):
    seed,pool=JOBS[run.name]
    verified=permitted(run.root,run.name,regression)
    dest=run.root/run.name
    dest.mkdir()
    run.archive(FILES)
    split="train" if pool else "dev"
    spec=dict(seed=seed,train_pool=pool,noise=seed+1,reset=seed+2,split=split,
              role="diagnostic_only",test="sealed",hashes=verified,regression=regression,
              version=monitor.VERSION,n=panel.N)
    save(dest/"spec.json",spec)
    run.status(stage="exit_ground",seed=seed,lanes=panel.N)
    with reserve():
        env,actor=panel._model(panel.N,seed)
    rng=torch.Generator(device=env.device).manual_seed(seed)
    cases=_sample_cases(torch.ones_like(env.ids),"box",rng,split)
    noise=panel.clouds(cases[0],seed+1)
    static=panel._start(env,seed,cases)
    if pool:
        base=panel.load(run.root/pool/"static.pt")
        for k in ("size","goal","rotation","start","initial_qpos","scoring_goal","scoring_points"):
            torch.testing.assert_close(static[k].cpu(),base[k],rtol=0,atol=0)
    collector=Collect(env.ids)
    with monitor.controller():
        prefix,steps=panel._roll(env,actor,noise,run.check,collector=collector)
        group=collector.finish()
        src,age,snap,hist,features,sensor=group
        if env.p.history_t.any():
            raise ValueError("Insufficient simulation scratch")
        np.save(dest/"ground-height.npy",sensor,allow_pickle=False)
        panel._save(dest/"state.pt",dict(source=src.cpu(),age=age.cpu(),
             snapshot={k:v.cpu() for k,v in snap.data.items()},history=hist.cpu(),features=features.cpu(),
             static={k:v.cpu() for k,v in static.items()},spec=spec))
        originals=panel._score_save(dest/"ground",prefix,static,np.arange(panel.N),np.zeros(panel.N,int))
    alarms=monitor.certify(dest/"ground.npz",sensor,np.zeros(panel.N,bool))
    save(dest/"ground-alarms.json",alarms)
    expected={j:v["alarm"] for j,v in enumerate(alarms) if v["alarm"] is not None}
    if expected!=dict(zip(src.tolist(),age.tolist(),strict=True)) or any(r["changed"] for r in originals):
        raise ValueError("Alarm archive and measured decisions disagree")
    del env,actor,collector
    gc.collect()
    torch.cuda.empty_cache()
    post=[]
    proofs=[]
    error=0.
    for start in range(0,len(src),CHUNK):
        details,changed,cost,delta=continuations(run,dest,seed,static,noise,prefix,originals,group,start)
        steps+=cost
        error=max(error,delta)
        proofs.extend(details)
        post.extend(changed)
        save(dest/"pairings.json",proofs)
        gc.collect()
        torch.cuda.empty_cache()
        if any("tipped" in item["added"] for item in proofs):
            save(dest/"rejected.json",dict(reason="new_tip",covered=len(proofs),spec=spec))
            return "exit_new_tip"
    report=summarize(originals,proofs,post)
    save(dest/"result.json",dict(spec=spec,simulated_steps=steps,max_command_difference=error,
             supervised_updates=0,ppo_updates=0,**report))
    return "exit_panel_recorded"


if __name__ == "__main__":
    root,job,regression=sys.argv[1:]
    Run(root,job,2200).execute(execute,regression)
