"""3.3.9-D1. Diagnostic for one known chassis strike after losing a box in a turn."""
from pathlib import Path
from unittest.mock import patch
import sys

import numpy as np
import torch

from tacdex.cartesian import protect_chassis
from harbor.teacher22.authority_model import wheel_commands
from . import brake, panel
from .capacity import reserve
from .evidence import HAZARDS, read, save
from .night import Run
from .rank_check import STREAMS
from .turn import Window

VERSION = "3.3.9-D1"
ARMS = ("F","R1","repeat","taper")
SOURCE = 53
SEED = 3490000
REPEATS = 32
STEP = .08
FILES = ["corner_fault.py","brake.py","capacity.py","policy.py","hold.py","night.py",
         "panel.py","turn.py","rank_check.py","PLAN.md"]
CHANNELS = ("radius_m","closing_m","prior_turn","candidate","trigger","live","limited",
            "before","after","delta_wheel","delta_speed","delta_arm","enabled","delta_turn")


def trigger(valid, radius, closing, prior):
    return valid & (radius<.57) & (closing>.035) & (prior.abs()>.7)


def limited(request, prior):
    cap = (prior.abs()-STEP).clamp_min(0.)
    return request.clamp(-cap,cap)


class Taper(brake.Braked):
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw)
        self.latched = torch.zeros_like(self.braking)
        self.trial = None
        self.log = None

    def act(self,obs,choices=None):
        original = super().act(obs,choices)
        prev = obs["proprio"][:,-1]
        current = self.history[:,-1,3:5].norm(dim=1)
        past = self.history[:,-11,3:5].norm(dim=1)
        valid = (self.phase & self.loaded & self.drive_gate & ~self.braking
                 & (self.history[:,-11,15]>.5))
        yes = trigger(valid, current, past-current, prev)
        self.latched |= yes & self.trial
        active = self.latched & valid
        before = self.request[:,1]
        after = torch.where(active, limited(before,prev), before)
        # Use exactly the same two protection calls and wheel-command conversion as R1.
        a = obs["grasp_adjust"]
        self.request = torch.stack((self.request[:,0],after),1)
        guarded = protect_chassis(torch.cat((self.nominal[:,:12],self.request),1),a)
        self.first = torch.where(active[:,None],guarded[:,12:],self.first)
        action = torch.cat((original[:,:12],self.first),1)
        self.expected = protect_chassis(action.clamp(-1,1),a)
        wheels = wheel_commands(self.env,action,a)
        changed = (self.wheels-wheels).abs().amax(1)
        delta = (original-action).abs()
        self.log.append(torch.stack((current,past-current,prev,valid,yes,active,
                         (after-before).abs()>1e-6,before,after,changed,delta[:,12],
                         delta[:,:12].amax(1),self.trial,delta[:,13]),1))
        self.wheels = wheels
        return action


def first(x):
    found = np.flatnonzero(x)
    return int(found[0]) if len(found) else None


def audit(path, log, scores, choices):
    braking = brake.proof(path)
    with np.load(path) as z:
        start, end, src = z["branch_frame"], z["steps"], z["source"]
        obs = {k:z[k] for k in ("chassis_hit_50hz","wrist_end_N","tipped","dropped")}
    n = REPEATS*len(ARMS)
    if (len(scores)!=n or len(braking)!=n or len(choices)!=n or (src!=SOURCE).any()
            or log.shape[1:]!=(n,len(CHANNELS)) or not np.isfinite(log).all()
            or len(log)<(end-start).max() or (start!=start[0]).any()):
        raise ValueError("Incomplete replay")
    out = []
    for j,s in enumerate(scores):
        test = j%4==3
        data = log[:end[j]-start[j],j].T
        radius, closing, prev, valid, flag, active, changed, base, drive, wheel, v, arms, enabled, turn = data
        want = ((valid>.5)&(radius<.57)&(closing>.035)&(np.abs(prev)>.7))
        mask = np.maximum.accumulate(want)&(valid>.5)&test
        cap = np.maximum(np.abs(prev)-STEP,0.)
        expected = np.where(mask,np.clip(base,-cap,cap),base)
        if (not np.array_equal(flag>.5,want) or not np.array_equal(active>.5,mask)
                or not np.all((enabled>.5)==test) or not np.allclose(drive,expected,atol=1e-6,rtol=0)
                or not np.array_equal(changed>.5,np.abs(expected-base)>1e-6)
                or (wheel[~mask]>1e-5).any() or (turn[~mask]>1e-6).any()
                or (arms>1e-6).any() or (v>1e-6).any() or s["source"]!=SOURCE
                or (j%4==0 and (choices[j] or s["changed"] or braking[j] is not None))):
            raise ValueError("Change outside registered steering intervention")
        response = first(wheel>1e-5)
        if response is not None:
            response += int(start[j])
        def time(name):
            return first(obs[name][:end[j],j]>0)
        event = {k:time(a) for k,a in zip(("chassis","wrist","tipped","dropped"),obs,strict=True)}
        if any((event[k] is not None)!=bool(s[k]) for k in event):
            raise ValueError("Changed event history")
        out.append(dict(index=j//4,arm=ARMS[j%4],action=int(choices[j]),brake=braking[j],
             signal=bool(want.any()),triggered=bool(mask.any()),changed_steps=int((wheel>1e-5).sum()),
             response=response,events=event,success=s["success"],clean=s["clean_carry"]))
    return out


def summarize(rows):
    if len(rows)!=REPEATS*4 or any(r["arm"]!=ARMS[i%4] or r["index"]!=i//4 for i,r in enumerate(rows)):
        raise ValueError("Unmatched histories")
    events = (*HAZARDS,"dropped")
    stats = {}
    for j,arm in enumerate(ARMS):
        sample = rows[j::4]
        stats[arm] = dict(n=len(sample),pivot=sum(bool(r["action"]) for r in sample),
                actual=sum(r["response"] is not None for r in sample),
                trigger=sum(r["triggered"] for r in sample),
                clean=sum(r["clean"] for r in sample),success=sum(r["success"] for r in sample),
                **{k:sum(r["events"][k] is not None for r in sample) for k in events})
    paired = {}
    for k in events:
        prevented, added, disagree, new_vs_f = [], [], [], []
        for i in range(REPEATS):
            f,a,b,y = rows[i*4:i*4+4]
            ef,ea,eb,ey = [r["events"][k] for r in (f,a,b,y)]
            if (ea is None)!=(eb is None):
                disagree.append(i)
            if (ea is not None and eb is not None and ey is None and y["response"] is not None
                    and y["response"]<min(ea,eb) and a["action"]==b["action"]==y["action"]==2):
                prevented.append(i)
            if ey is not None and (ea is None or eb is None):
                added.append(i)
            if ey is not None and ef is None:
                new_vs_f.append(i)
        paired[k] = dict(absent_after_response=prevented,added_vs_either=added,
                         ref_disagreement=disagree,new_vs_f=new_vs_f)
    return dict(arms=stats,paired=paired,trip=bool(stats["taper"]["tipped"]))


@torch.inference_mode()
def test(run):
    root = run.root
    src = root/"policy02"/"cases00"
    if (read(root/"check06-end.json")["result"]!="policy_gate_failed"
            or read(src/"spec.json")["seed"]!=SEED or read(root/"check06"/"frozen.json")["streams"]!=list(STREAMS)):
        raise ValueError("Fault study requires original failed panel")
    rows = []
    for i in range(2):
        values = read(root/"check06"/f"cases00-{i}-audit.json")
        case, = [v for v in values if v["source"]==SOURCE]
        if (case["seed"]!=SEED or case["stage"]!="loaded"
                or not any("chassis" in v["added"] and v["changed"] for v in case["scores"].values())):
            raise ValueError("Fault not present in reference")
        rows.append(case)
    if (rows[0]["index"]!=rows[1]["index"] or rows[0]["age"]!=rows[1]["age"]):
        raise ValueError("Inconsistent initial state")
    dest = root/run.name
    dest.mkdir()
    run.archive(FILES)
    save(dest/"protocol.json",dict(version=VERSION,source=SOURCE,seed=SEED,case=rows,
             streams=STREAMS,branches=ARMS,repeats=REPEATS,step=STEP,channels=CHANNELS,
             role="known_fault_only",test="sealed"))
    report = dict(version=VERSION,summaries=[],new_tip=False,test="sealed",training=False)
    lanes = REPEATS*4
    with reserve():
        replay = panel.Replay(src,lanes)
    ids = replay.env.ids
    for i,stream in enumerate(STREAMS):
        run.status(stage="corner_fault",source=SOURCE,lanes=lanes,stream=stream)
        window = Window(ids)
        replay.noise = None
        replay.noise = panel.clouds(replay.static["size"].to(ids.device),SEED+stream)
        log = []
        def decision(x):
            return torch.where((ids%4!=0)&brake.permitted(x),2,0)
        def choose(c,obs,t):
            c.trial = ids%4==3
            c.log = log
            return window.act(c,obs,decision)
        path = dest/f"trial-{i}"
        with brake.controller(),patch.object(panel,"Control32",Taper):
            results,_ = replay.play([rows[i]["index"]]*lanes,choose,path,run.check)
        if replay.env.p.history_t.any():
            raise ValueError("Invalid physics")
        detail = torch.stack(log).cpu().numpy()
        np.save(dest/f"signals-{i}.npy",detail,allow_pickle=False)
        record = audit(path.with_suffix(".npz"),detail,results,window.choices.cpu().tolist())
        save(dest/f"audit-{i}.json",record)
        summary = summarize(record)
        report["summaries"].append(summary)
        report["new_tip"] |= summary["trip"]
        save(dest/"result.json",report)
        if report["new_tip"]:
            return "fault_tip_stop"
    return "known_fault_diagnostic"


if __name__=="__main__":
    root, = sys.argv[1:]
    Run(root,"corner53",1000).execute(test)
