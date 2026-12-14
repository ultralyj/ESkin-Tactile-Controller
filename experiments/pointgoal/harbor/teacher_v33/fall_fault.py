"""3.3.5-D1. Fault regressions only, never independent performance evidence."""
import gc
import sys

import numpy as np
import torch

from . import fall_exit as exit_f, panel
from .capacity import reserve
from .evidence import read, save, HAZARDS
from .night import Run
from .stress import SurfaceStreams


N = 64
ARMS = ("F","Frepeat","exit")
FAULTS = (("motion04",4473397,261), ("additional01",432303,239))


def match_clouds(root,replay,source):
    """Reuse the exact two surface rows, including their original batch shape."""
    record, = [r for r in read(root/"gate04"/"screen.json") if r["source"]==source]
    trials = record["trials"]
    a,b = trials
    if (a["file"]!=b["file"] or a["stream"]!=b["stream"]
            or any(x["presented"] or not x["tip"] for x in trials)):
        raise ValueError("Expected the original unactuated fault")
    with np.load(root/"gate04"/a["file"]) as z:
        src=z["source"][::3]
    ids=replay.env.ids
    members=ids.new_tensor([a["stream_row"],b["stream_row"]])
    if any(src[x["stream_row"]]!=source for x in trials):
        raise ValueError("Incorrect stream alignment")
    new=SurfaceStreams(replay,ids.new_tensor(src),3,a["stream"])
    # Each F/Frepeat/exit triple receives the same surface, alternating the two observations.
    new.lane = members[(ids//3)%2]
    new.src = torch.full_like(ids,source)
    replay.noise = new
    return dict(stream=a["stream"],source_rows=src.tolist(),row_cycle=members.tolist())


def summary(scores,proofs):
    by_arm={}
    for j,name in enumerate(ARMS):
        lanes = scores[j::3]
        certs = proofs[j::3]
        if len(lanes)!=N or len(certs)!=N:
            raise ValueError("Missing regression")
        trips = [v["travel_after_drop_m"] for v in certs if v["drop"] is not None]
        by_arm[name] = dict(n=N,alarm=sum(c["alarm"] is not None for c in certs),
              activated=sum(c["activated"] for c in certs),physical=sum(c["effect"] is not None for c in certs),
              remain=sum(c["final_command"]>1e-6 for c in certs),
              guard=sum(c["guard_steps"]>0 for c in certs),
              stopped=sum(c["stopped_steps"]>0 for c in certs),
              drift_max=max(c["drift"] for c in certs),
              median_after_drop_m=float(np.median(trips)) if trips else None,
              **{k:sum(bool(r[k]) for r in lanes) for k in ("dropped","success","clean_carry",*HAZARDS)})
    y=by_arm["exit"]
    if (by_arm["F"]["activated"] or by_arm["Frepeat"]["activated"]
            or any(r["changed"] for k,r in enumerate(scores) if k%3!=2)):
        raise ValueError("Exit changed the original teacher")
    passed = (not y["tipped"] and y["activated"]==N and y["physical"]==N
              and y["drift_max"]<=1e-5 and y["dropped"]==N
              and all(y[k]<=max(by_arm["F"][k],by_arm["Frepeat"][k]) for k in HAZARDS))
    if len(scores)!=3*N:
        raise ValueError("Incomplete numerical regression")
    # Only a trigger/servo check if the reference pair did not reproduce an event.
    comparison={}
    for key in HAZARDS:
        flags=np.asarray([s[key] for s in scores],bool).reshape(N,3)
        f,r,y=flags.T
        comparison[key]=dict(reproduced=bool((f|r).any()),both_controls=int((f&r).sum()),
            control_disagreement=int((f!=r).sum()),both_present_exit_absent=int((f&r&~y).sum()),
            either_absent_exit_present=int(((~f|~r)&y).sum()))
    return dict(outcomes=by_arm,passed=passed,paired=comparison,
                criterion="trigger_and_hold_in_F_only_not_evidence_of_causing_or_preventing_tip")


@torch.inference_mode()
def case(run,folder,pool,seed,source):
    src=run.root/pool
    row,=[s for s in read(src/"states.json") if s["source"]==source and s["stage"]!="late"]
    spec=read(src/"spec.json")
    if spec["seed"]!=seed:
        raise ValueError("Wrong source pool")
    count = N*len(ARMS)
    run.status(stage="cloud_exit_regression",seed=seed,source=source,lanes=count)
    with reserve():
        replay=panel.Replay(src,count)
    ids = replay.env.ids
    active = ids%3==2
    stream = dict(stream=spec["sample_seed"],source=source)
    if pool=="motion04":
        replay.noise=None
        stream=match_clouds(run.root,replay,source)
    save(folder/"spec.json",dict(pool=pool,seed=seed,row=row,stream=stream,labels=ARMS,repeats=N,
            version=exit_f.VERSION,test="sealed",role="fault_reproduction",observation_starts_at=row["age"]))
    alarm = exit_f.Alarm(ids)
    heights=torch.zeros((panel.H,count,2),device=ids.device)
    def choose(c,obs,t):
        z=exit_f.minima(obs["cloud"])
        heights[row["age"]+t].copy_(z)
        c.stop_now = alarm.update(z) & active
        return None
    with exit_f.controller():
        scores,_=replay.play([row["index"]]*count,choose,folder/"replay",run.check)
    if replay.env.p.history_t.any() or alarm.invalid.any():
        raise ValueError("Invalid sensor or physics state")
    heights=heights.cpu().numpy()
    np.save(folder/"height_m.npy",heights,allow_pickle=False)
    proofs=exit_f.certify(folder/"replay.npz",heights,active.cpu().numpy())
    save(folder/"proofs.json",proofs)
    result = summary(scores,proofs)
    result["context"] = ("unactuated_numerical_sensitivity" if pool=="motion04"
                         else "F_only_same_case_without_the_old_pivot")
    save(folder/"result.json",result)
    return result


def test(run):
    folder=run.root/run.name
    folder.mkdir()
    run.archive(exit_f.FILES+["fall_fault.py"])
    report=dict(version=exit_f.VERSION,role="regression_only",scenes={},test="sealed",
                supervised_updates=0,ppo_updates=0,passed=False)
    for pool,seed,source in FAULTS:
        dest=folder/pool
        dest.mkdir()
        report["scenes"][pool]=case(run,dest,pool,seed,source)
        gc.collect()
        torch.cuda.empty_cache()
        save(folder/"result.json",report)
    report["passed"]=all(r["passed"] for r in report["scenes"].values())
    save(folder/"result.json",report)
    return "exit_regression_passed" if report["passed"] else "review_exit"


if __name__ == "__main__":
    root,name=sys.argv[1:]
    Run(root,name,1250).execute(test)
