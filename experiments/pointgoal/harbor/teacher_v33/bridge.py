"""3.3.7-D2. Test early load transfer without changing frozen R1 or D1."""
from contextlib import contextmanager
import sys
from unittest.mock import patch

import numpy as np
import torch

from . import brake, load_shift as d1, panel, shift_trial as pilot
from .evidence import HAZARDS, read, save
from .night import Run

VERSION="3.3.7-D2"
LIMIT=40
SOURCES={"batch00":("bound00",781050),"additional01":("bound01",783050)}


class Continuous(d1.Grace):
    def __init__(self,ids):
        super().__init__(ids)
        self.missing=torch.zeros_like(ids)
        self.available=torch.zeros_like(self.seen)

    def manage(self,enabled,phase,parked,raw,loss,normal,load,height):
        good=(phase & ~parked & (normal>d1.MIN_NORMAL) & (load>=d1.MIN_LOAD)
              & (load<=d1.MAX_LOAD) & (height>=d1.MIN_HEIGHT))
        self.steady=torch.where(good,self.steady+1,0)
        begin=enabled & self.available & ~self.seen & ~raw & (loss==0) & (self.steady>=5)
        self.seen |= begin
        self.missing=torch.where(raw,0,self.missing+1)
        active=self.open | begin
        closing=active & (~good | (self.ticks>=LIMIT) | ~self.available)
        self.open=active & ~closing
        extend=self.open & ~raw
        self.ticks+=self.open.long()
        return good,begin,extend,closing & (self.missing>=5),closing


class Bridge(d1.LoadShift):
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        self.grace=Continuous(self.env.ids)

    def act(self,obs,choices=None):
        self.grace.available=self.carry & self.air
        # If contact disappears early, R1 must see all preceding real misses.
        self.loss=torch.where(self.grace.open,self.grace.missing.clamp_max(4),self.loss)
        cmd=super().act(obs,choices)
        # At the first unsupported tick the original R1 freezes the arm reference
        # but still drives with F. Compute this same-state reference before step().
        self.entry=torch.cat((self.f_wheels,self.env.p.ctrl[:,2:]),1)
        return cmd


@contextmanager
def controller():
    with patch.object(panel,"Control32",Bridge),patch.object(panel,"_audit",brake.audit):
        yield


def confirm_window(log,prior,impulses,weight,age,end,lane):
    data=log[:end-age,lane]
    begins=np.flatnonzero(data[:,4]>.5)
    use=np.flatnonzero(data[:,5]>.5)
    closure=np.flatnonzero(data[:,8]>.5)
    forced=np.flatnonzero(data[:,6]>.5)
    if len(begins)>1 or len(closure)>1 or len(forced)>1 or len(use)>LIMIT:
        raise ValueError("Repeated or excessive transfer")
    if not len(begins):
        if len(use) or len(closure) or len(forced):
            raise ValueError("Effect without eligibility")
        return None,0,0.,None
    start=int(begins[0])
    t=age+start
    stop=int(closure[0]) if len(closure) else len(data)
    if (start<4 or t<5 or not prior[t-1,lane] or prior[t,lane] or stop<=start
            or stop>start+LIMIT or not (data[start-4:stop,3]>.5).all()):
        raise ValueError("Early or late transfer")
    expected=np.flatnonzero(~prior[t:age+stop,lane])+start
    if not np.array_equal(expected,use):
        raise ValueError("Discontinuous transfer or changed truth")
    frames=impulses[t-5:age+stop-1,lane]
    load=(frames[:,:2]+frames[:,2:4])/weight
    physical=data[start-4:stop]
    normal=load[...,0].min(1)
    uplift=load[...,1].sum(1)
    np.testing.assert_allclose(normal,physical[:,0],rtol=2e-5,atol=1e-6)
    np.testing.assert_allclose(uplift,physical[:,1],rtol=2e-5,atol=1e-6)
    if not ((normal>d1.MIN_NORMAL).all() and (uplift>=d1.MIN_LOAD).all()
            and (uplift<=d1.MAX_LOAD).all() and (physical[:,2]>=d1.MIN_HEIGHT).all()):
        raise ValueError("Applied command outside verified support range")
    must_stop=stop<len(data) and not prior[age+stop-4:age+stop+1,lane].any()
    if bool(len(forced))!=must_stop or (must_stop and forced[0]!=stop):
        raise ValueError("Failure to restore the raw count on exit")
    return int(t),len(use),float(data[start,7]),int(age+stop) if must_stop else None


def inspect(file,log,weight_dt,arm_idx,scores,proofs,choices,reps,rows):
    with np.load(file) as z:
        starts,ends,arms,prior,q,who=(z[k] for k in ("branch_frame","steps","armor_impulse_Ns",
                                                       "prior_load","qpos","source"))
    result=[]
    w=len(pilot.ARMS)
    for i,row in enumerate(rows):
        trials=[]
        for j in range(reps):
            idx=i*reps+j
            f=idx*w
            y=f+w-1
            if (choices[idx][:2]!=[0,0] or any(t["changed"] for t in scores[f:f+2])
                    or not (who[f:y+1]==row["source"]).all() or not (starts[f:y+1]==row["age"]).all()
                    or (log[:,f:y,4:7]>.5).any() or not np.isfinite(log[:,y]).all()):
                raise ValueError("Changed controls or inconsistent decision")
            t,count,effect,park=confirm_window(log,prior,arms,weight_dt[y],starts[y],ends[y],y)
            if park is not None and (not proofs[y] or proofs[y]["first"]!=park):
                raise ValueError("Did not brake at the first required tick")
            if t is not None and (not choices[idx][-1] or proofs[y] and proofs[y]["first"]<=t):
                raise ValueError("Improper state for continuation")
            move=float(np.abs(q[t:min(t+10,ends[y]),y][:,arm_idx]-q[t-1,y,arm_idx]).max()) if t else 0.
            action=scores[y]
            comparison=scores[f:y]
            added=[k for k in HAZARDS if action[k] and not all(r[k] for r in comparison)]
            lost=any((r["success"] and not action["success"]) or (r["clean_carry"]
                     and not action["clean_carry"]) for r in comparison)
            actual=bool(t is not None and effect>1e-5 and move>1e-5)
            win=bool(actual and not any(r["success"] for r in comparison) and action["clean_carry"]
                     and not added and not proofs[y] and choices[idx][2:]==[2,2,2])
            trials.append(dict(draw=j,lane=y,begin=t,changes=count,command_effect=effect,
                   joint_motion=move,actual=actual,win=win,lost=lost,added=added,brake=proofs[y],
                   clean=[r["clean_carry"] for r in scores[f:y+1]],
                   base_disagreement=any(a["success"]!=b["success"] or a["clean_carry"]!=b["clean_carry"]
                                       for a,b in (comparison[:2],comparison[2:]))))
        result.append(dict(**row,trials=trials))
    return result


def run_test(run):
    before=read(run.root/"shift01"/"result.json")
    if before["version"]!=d1.VERSION or before["tips"] or before["passed"]:
        raise ValueError("This follow-up is specific to the unsuccessful D1")
    with (patch.object(d1,"VERSION",VERSION),patch.object(d1,"LIMIT",LIMIT),
          patch.object(d1,"FILES",d1.FILES+["bridge.py"]),patch.object(d1,"controller",controller),
          patch.object(pilot,"SOURCES",SOURCES),patch.object(pilot,"inspect",inspect)):
        status=pilot.test(run)
    output=run.root/run.name/"result.json"
    records=read(output)
    if records["passed"]:
        bad=[[tag,pool,r["source"]] for tag in ("screen","stress")
             for pool,rows in records[tag].items() for r in rows
             if any(t["lost"] or t["added"] for t in r["trials"])]
        if bad:
            records.update(passed=False,harm=bad)
            save(output,records)
            return "unsuitable_for_expansion"
    return status


if __name__=="__main__":
    root,job=sys.argv[1:]
    Run(root,job,2100).execute(run_test)
