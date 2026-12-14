"""3.4.2-A1. Verify written terminal experiments with NumPy, independent of Warp."""
from datetime import datetime
from pathlib import Path
import sys

import numpy as np

from .arrival_eval import MODES, aggregate
from .audit_night import RISKS, digest, read, require, save, verify_batch
from .summarize import export


def verify_row(base,trace,case,r,mode):
    j,at = r["lane"],case["first_end"]
    i = case["case"]
    valid = trace["valid"][:,j]
    k = int(valid.sum())
    require(trace["source"][j]==i and trace["at"][j]==at and trace["mode"][j]==mode,"wrong branch")
    require(valid[:k].all() and k>0 and r["end"]==k+at<=min(at+75,1000),"bad endpoint")
    suffix = slice(0,k),j
    reference = trace["reference_action"][0,j]
    require(np.abs(reference-base["applied_action_50hz"][at,i]).max()<=1e-6,"wrong first F")
    ctrl = trace["ctrl"][suffix]
    diff = np.abs(ctrl-trace["reference_ctrl"][suffix])
    if mode&2:
        require(np.abs(ctrl[:,2:]-base["ctrl"][at-1,i,2:]).max()<=1e-5,"arm drift")
    else:
        require(diff[:,2:].max()<=1e-5,"unplanned arm intervention")
    if not mode&1:
        require(diff[:,:2].max()<=2e-6,"unplanned wheel intervention")
    u = trace["applied_action_50hz"][suffix]
    v,w = .35*u[:,12],.8*u[:,13]
    targets = np.stack(((v+w*.34375/2)/.0845, -(v-w*.34375/2)/.0845),1)
    require(np.max(np.abs(targets-ctrl[:,:2]))<=2e-6,"wheel mapping")
    effective = np.flatnonzero(diff.max(1)>1e-5)
    first = int(at+effective[0]+1) if len(effective) else None
    require(first==r["first_effective"] and (first is not None and first<=at+k-25)==r["effective_early"],
            "intervention timestamp")
    def combined(key):
        return np.concatenate((base[key][:at,i],trace[key][suffix]),axis=0)
    y = combined("height_m")>.05
    a = combined("armor_impulse_Ns")
    arms = a[:,:2]+a[:,2:4]
    contact = (arms[:,:,0]>2e-5).all(1)
    supported = y & contact & (arms[:,:,1]>0).all(1)
    require(supported[at-1],"unloaded fork")
    flags = dict(chassis=bool(combined("chassis_hit_50hz").any()),
                 wrist=bool((combined("wrist_end_N")>0).any()),tipped=bool(combined("tipped").any()),
                 landed=bool(((a[1:,8,0]>0)&np.maximum.accumulate(y[:-1])).any()),
                 dropped=bool(combined("dropped").any()),
                 regrasp=bool((np.diff(np.flatnonzero(contact))>5).any()))
    require(all(flags[f]==r[f] for f in RISKS),"event mismatch")
    require((k+at==min(at+75,1000)) or flags["tipped"],"short tail")
    xyz = combined("box_pose_50hz")[:,:2]
    direction = base["goal"][i,:2]-base["start"][i,:2]
    fraction = float((xyz[-1]-xyz[supported.argmax()]) @ direction / (direction @ direction))
    error = combined("error_m")
    require(bool((error[:at-1]>=.02).all() and error[at-1]<.02),"not first hit")
    clean = not any(flags.values()) and fraction>=.5
    slow = (combined("speeds") < [.03,.1,.03,.1]).all(1)
    streak = int(np.cumprod((supported & slow & (error<.02))[-25:][::-1]).sum())
    settled = bool(clean and streak==25)
    progress = np.clip((-np.diff(error).astype(float))[supported[:-1]&supported[1:]].sum() /
                       max(.02,float(base["initial_error_m"][i])),-1,1)
    reward = (1.5*progress+clean*(2+streak/25)+4*settled
              -2*any(flags[f] for f in RISKS[3:])-3*sum(flags[f] for f in RISKS[:3]))
    require(settled==r["settled"] and streak==r["quiet_ticks"] and abs(reward-r["reward"])<1e-5,
            "terminal score")
    return dict(seed=case["seed"],case=i,mode=("F",*MODES)[mode],lane=j,hit_tick=at,
                end=at+k,settled=settled,extended_clean=clean,first_effective=first,
                wheel_tick=r["wheel_effective"],arm_tick=r["arm_effective"],
                streak=streak,drop=flags["dropped"],reward=r["reward"],**r["tail"])


def audit(root,dest):
    report = read(dest/"result.json")
    require(report["launch_sha"]==digest(root/"audit/launch.json") and
            report["main_sha"]==digest(root/"summary.json"),"main source drift")
    for k,v in report["hashes"].items():
        require(digest(Path(__file__).parent/k)==v,f"changed implementation {k}")
    records = []
    summary = {}
    for stage in ("paired","confirm"):
        if stage not in report:
            continue
        modes = MODES if stage=="paired" else (report["frozen"],)
        pools = []
        for seed in report[stage]["finished"]:
            folder = dest/str(seed)
            pool = read(folder/"pool.json")
            require(pool["seed"]==seed,"wrong seed")
            base_file = folder/"floor.json"
            verified = verify_batch(base_file,read(base_file))
            require(verified["npz_sha"]==pool["source_sha"] and verified["static"]==pool["static"],
                    "damaged floor")
            if stage=="paired":
                require(pool["static"]==read(root/f"audit/batches/screen-{seed}-0-0.json")["static"],
                        "not original scene")
            with np.load(folder/"floor.npz") as z:
                base = dict(z)
            trace = {}
            for case in pool["cases"]:
                archive = case["archive"]
                if archive not in trace:
                    with np.load(folder/archive) as z:
                        trace[archive] = dict(z)
                    require(trace[archive]["source_sha"].item()==pool["source_sha"],"foreign suffix")
                require(set(case["variants"])==set(["F",*modes]),"missing mode")
                for name,rows in case["variants"].items():
                    require(len(rows)==2,"not paired")
                    for r in rows:
                        records.append(dict(stage=stage,**verify_row(base,trace[archive],case,r,
                                              ("F",*MODES).index(name))))
            pools.append(pool)
        results = aggregate(pools,modes)
        require(all(results[k]==report[stage][k] for k in results),"decision mismatch")
        summary[stage] = dict(pools=len(pools),floor=results["floor"],eligible=results["eligible"],
                              F=results["F_settled"],F_disagree=results["F_disagree"],
                              F_original_disagree=results["F_vs_ground_disagree"],
                              modes={k:dict(settled=v["settled"],gains=v["gain"],losses=v["lost"],
                                            incidents=len(v["incidents"]),passed=v["passed"])
                                     for k,v in results["modes"].items()})
    doc = dict(version="3.4.2-A1",time=datetime.now().astimezone().isoformat(timespec="seconds"),
               status=report["status"],branches=len(records),summary=summary)
    save(dest/"audit.json",doc)
    export(dest/"verified.csv",records)
    print(doc)


if __name__=="__main__":
    audit(Path(sys.argv[1]),Path(sys.argv[2]))
