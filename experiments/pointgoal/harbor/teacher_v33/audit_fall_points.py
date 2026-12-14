"""3.3.5-D1.1. CPU inspection of point-alarm activation and event ordering on retained trials."""
from pathlib import Path
import sys

import numpy as np
import torch

from harbor.pointgoal import core
from . import audit_air as replay, fall_fault as fault, fall_panel as screen, fall_exit as alarm
from .evidence import HAZARDS,read,save


def peak(a,b):
    return float(np.abs(a-b).max(initial=0.))


def geometry(series,path,starts,ends):
    # The target is static in the world; yaw-only re-expression keeps z unchanged.
    with np.load(path) as z:
        goal = z["target_world"][:,:,2].min(1)
        q = z["qpos"]
        initial = z["initial_qpos"][:,2]
    z0 = np.vstack((initial,q[:-1,:,2]))
    times = np.arange(len(q))[:,None]
    live = (times>=starts)&(times<ends)
    expected = goal[None,:]-z0+.25
    err = peak(expected[live],series[:,:,1][live])
    if not np.isfinite(err) or err>1.e-5:
        raise ValueError(f"Target measurement does not match clock: {err}")
    return err


def detail(path,label,series,src,age,armed,lo=None):
    record,rows = replay.verify_replay(path,label,src,age)
    file = path/(label+".npz")
    with np.load(file) as z:
        for k in ("wrist_end_N","chassis_hit_50hz","tipped","dropped"):
            record[k] = z[k]
        effect = alarm.audit(dict(audit=z["audit"]),age,record["steps"])
    if not np.array_equal(effect[:,3],np.array([r["changed"] for r in rows])):
        raise ValueError("Inconsistent actuation count")
    error = geometry(series,file,age,record["steps"])
    proofs = alarm.certify(file,series,armed,lo)
    return record,rows,proofs,error


def known(path,source):
    info = read(path/"spec.json")
    n = fault.N*3
    age = info["row"]["age"]
    if info["test"]!="sealed" or info["row"]["source"]!=source or info["repeats"]!=fault.N:
        raise ValueError("Incorrect regression samples")
    view,rows,checks,error = detail(path,"replay",np.load(path/"height_m.npy",allow_pickle=False),
               np.full(n,source),np.full(n,age),np.arange(n)%3==2)
    final = read(path/"result.json")
    if checks!=read(path/"proofs.json") or any(final[k]!=v for k,v in fault.summary(rows,checks).items()):
        raise ValueError("Changed event counts")
    count = 0
    common = 0
    for j in range(0,n,3):
        t = checks[j+2]["effect"]
        if t is None or not all(r["tipped"] for r in rows[j:j+2]) or rows[j+2]["tipped"]:
            continue
        if t>=min(checks[u]["tip"] for u in range(j,j+2)):
            continue
        count += 1
        if (all(peak(view[k][:t,j:j+2],view[k][:t,j+2:j+3])<=1e-5
                for k in ("qpos","ctrl","applied_action_50hz"))
                and all(checks[u]["alarm"]==checks[j+2]["alarm"] for u in (j,j+1))):
            common += 1
    return dict(source=source,both_tips_exit_absent_after_command=count,
                matched_until_response=common,goal_max_error_m=error,sha=core.sha(path/"replay.npz"))


def verify(root,job):
    folder = root/job
    doc = read(folder/"result.json")
    spec = read(folder/"spec.json")
    if (doc["spec"]!=spec or spec["seed"]!=screen.JOBS[job][0] or spec["test"]!="sealed"
            or screen.hashes()!=spec["hashes"] or spec["n"]!=screen.panel.N):
        raise ValueError("Different protocol")
    height = np.load(folder/"ground-height.npy",allow_pickle=False)
    base,originals,alarms,err = detail(folder,"ground",height,np.arange(spec["n"]),
                         np.zeros(spec["n"],int),np.zeros(spec["n"],bool))
    if alarms!=read(folder/"ground-alarms.json"):
        raise ValueError("Incorrect ground alarms")
    state = core.load(folder/"state.pt")
    indices = state["source"].numpy()
    ages = state["age"].numpy()
    if ({i:r["alarm"] for i,r in enumerate(alarms) if r["alarm"] is not None}
            !=dict(zip(indices,ages,strict=True)) or len(set(indices))!=len(indices)):
        raise ValueError("Inconsistent group")
    proofs,post,verified = [],[],[]
    results = read(folder/"pairings.json")
    mismatch = 0.
    for first in range(0,len(indices),screen.CHUNK):
        sl = slice(first,first+screen.CHUNK)
        src,age = np.repeat(indices[sl],3),np.repeat(ages[sl],3)
        key = "exit-"+str(first)
        heights = np.load(folder/(key+".npy"),allow_pickle=False)
        active = np.arange(len(src))%3==2
        view,rows,effects,delta = detail(folder,key,heights,src,age,active,np.zeros_like(age))
        err = max(err,delta)
        if effects!=read(folder/(key+"-audit.json")):
            raise ValueError("Incorrect exit records")
        servo = 0.
        for k,(j,t) in enumerate(zip(src,age,strict=True)):
            if (not np.array_equal(heights[:t+1,k],height[:t+1,j])
                    or any(not np.array_equal(view[name][:t,k],base[name][:t,j])
                           for name in ("qpos","ctrl","applied_action_50hz","done"))):
                raise ValueError("Prefix or decision-height mismatch")
            if not active[k]:
                mismatch = max(mismatch,peak(view["applied_action_50hz"][t,k],base["applied_action_50hz"][t,j]))
                servo = max(servo,peak(view["ctrl"][t,k],base["ctrl"][t,j]))
        if mismatch>screen.panel.TOL or servo>1.e-5:
            raise ValueError("Wrong original action on restoration")
        for k in range(0,len(src),3):
            j,t = int(src[k]),int(age[k])
            events = [screen.event_frames(base,base["steps"],j)]+[
                screen.event_frames(view,view["steps"],l) for l in (k,k+1)]
            event_times = {m:[v[m] for v in events] for m in HAZARDS}
            r = screen.comparison(originals[j],*rows[k:k+3],effects[k+2],event_times)
            distances = {tag:screen.travel(view["qpos"],view["steps"],k+i,t)
                         for i,tag in enumerate(("F","Frepeat","exit"))}
            distances["original"] = screen.travel(base["qpos"],base["steps"],j,t)
            r.update(travel_m=distances,file=key,lane=k+2,servo_error_batch=servo)
            proofs.append(r)
            post.append(rows[k+2])
            if r["prevented"]:
                confirmed = []
                for m in r["prevented"]:
                    until = min(*event_times[m],int(view["steps"][k+2]))
                    controls = (base["qpos"][t:until,j],view["qpos"][t:until,k],view["qpos"][t:until,k+1])
                    actual = view["qpos"][t:until,k+2]
                    if all(peak(actual,ref)>1e-6 for ref in controls):
                        confirmed.append(m)
                verified.append(dict(source=j,prevented=r["prevented"],physical=confirmed))
    if proofs!=results or doc["max_command_difference"]!=mismatch or any(
            doc[k]!=v for k,v in screen.summarize(originals,proofs,post).items()):
        raise ValueError("Changed pairings or totals")
    return dict(ground=spec["n"],n=len(indices),goal_max_error_m=err,control_error=mismatch,
                paired=verified,alarm_after_drop=sum(v["drop"] is not None and v["alarm"] is not None
                    and v["alarm"]>v["drop"] for v in alarms))

def audit(root,job):
    path = root/job
    end = read(root/(job+"-end.json"))
    result = read(path/"result.json")
    out = root/(job+"-recheck.json")
    if out.exists() or end["test"]!="sealed" or end["supervised_updates"] or end["ppo_updates"]:
        raise ValueError("Repeated check, used independent test or training")
    if job in screen.JOBS and end.get("result")=="exit_panel_recorded":
        findings = verify(root,job)
    elif job in ("fallFault01","fallFault02"):
        if (job=="fallFault01" and (end["stage"]!="failed" or "PermissionError" not in end["error"])
                or job=="fallFault02" and end["stage"]!="finished"):
            raise ValueError("Unexpected regression state")
        findings = {}
        for name,_,j in fault.FAULTS:
            if name not in result["scenes"] and job=="fallFault01" and name=="additional01":
                continue
            if read(path/name/"result.json")!=result["scenes"][name]:
                raise ValueError("Totals differ")
            findings[name] = known(path/name,j)
    else:
        raise ValueError("Not a completed fall investigation")
    save(out,dict(version="3.3.5-D1.1",test="sealed",job=job,checker=core.sha(Path(__file__)),
             original=core.sha(path/"result.json"),observations=findings))
    print(findings)


if __name__=="__main__":
    torch.set_num_threads(2)
    audit(Path(sys.argv[1]),sys.argv[2])
