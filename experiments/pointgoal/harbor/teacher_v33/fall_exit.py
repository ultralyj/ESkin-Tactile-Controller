"""3.3.5-D1. Point-only fall alarm and a stand-alone post-loss controller for F.

Only the two sensors' cloud minima arm and latch the exit. Commands are held by
the servo layer which always retains the existing chassis clearance constraint.
This module does not modify, train or authorize a turn selector.
"""
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import torch

from . import brake, panel


VERSION = "3.3.5-D1"
OFFSET_M = .25
HIGH_M = .09
LOW_M = .035
GOAL_M = .08
ARM_TICKS = 5
FALL_TICKS = 2
FILES = ["fall_exit.py","brake.py","hold.py","turn.py","policy.py","panel.py",
         "capacity.py","night.py","stress.py","PLAN.md"]


def minima(cloud):
    if cloud.ndim != 4 or cloud.shape[1:] != (2,128,6):
        raise ValueError("Expected the two 128-point observations")
    return cloud[:,:,:,2].amin(2)+OFFSET_M


class Alarm:
    def __init__(self,ids):
        self.high = torch.zeros_like(ids)
        self.low = torch.zeros_like(ids)
        self.armed = self.high.bool()
        self.latched = self.low.bool()
        self.invalid = self.high.bool()

    def update(self,height):
        current,goal = height.unbind(1)
        self.invalid |= ~torch.isfinite(height).all(1)
        air = (goal > GOAL_M) & ~self.invalid
        self.high = torch.where(air & (current>HIGH_M), self.high+1, 0)
        self.armed |= self.high>=ARM_TICKS
        self.low = torch.where(air & self.armed & (current<LOW_M), self.low+1, 0)
        before = self.latched
        self.latched = before | (self.low>=FALL_TICKS)
        return self.latched & ~before


def reconstruct(heights,starts,ends):
    """Independent CPU audit of the first causal pre-action alarm in every lane."""
    n = heights.shape[1]
    if heights.shape[2:]!=(2,) or starts.shape!=(n,) or ends.shape!=(n,):
        raise ValueError("Unexpected trigger geometry")
    times = np.arange(len(heights))[:,None]
    live = (times>=starts) & (times<ends)
    if not np.isfinite(heights[live]).all():
        raise ValueError("Invalid depth observation")
    a,b = heights.transpose(2,0,1)
    raised = live & (b>GOAL_M) & (a>HIGH_M)
    low = live & (b>GOAL_M) & (a<LOW_M)
    high = np.zeros_like(raised)
    for i in range(ARM_TICKS-1,len(heights)):
        high[i] = raised[i-ARM_TICKS+1:i+1].all(0)
    active = np.maximum.accumulate(high,axis=0)
    ready = active & low
    down = np.zeros_like(raised)
    for i in range(FALL_TICKS-1,len(heights)):
        down[i] = ready[i-FALL_TICKS+1:i+1].all(0)
    return np.maximum.accumulate(down,axis=0) & live


class ExitF(brake.Braked):
    """F until a verified cloud alarm, then reuse the audited stop request."""
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        self.stop_now = torch.zeros_like(self.used)

    def act(self,obs,choices=None):
        if choices is not None:
            raise ValueError("No pivot action in the F-only exit check")
        begin = self.stop_now & ~self.braking
        self.park = torch.where(begin[:,None],self.env.p.ctrl[:,2:],self.park)
        self.braking |= begin
        return super().act(obs,None)


class ResumeExit(ExitF):
    """Restore a pre-action descent snapshot, without needing a support label."""
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        self.first_restore = True

    def features(self,obs):
        history = super().features(obs)
        if self.first_restore:
            # The caller must also match the full cloud alarm history before scoring.
            height = minima(obs["cloud"])
            self.ready_mask = (height[:,0]<LOW_M) & (height[:,1]>GOAL_M)
            self.first_restore = False
        return history


def audit(trace,starts,ends):
    a=trace["audit"]
    if a.shape[-1]!=25:
        raise ValueError("Exit command table changed")
    times=np.arange(len(a))[:,None]
    live=(times>=starts) & (times<ends)
    gate=(a[...,22]>.5) & live
    drive=(a[...,23]>.5) & live
    tol=panel.TOL
    if (not np.array_equal(gate,drive) or not np.array_equal(gate,np.maximum.accumulate(gate,0)&live)
            or not np.isfinite(a[live]).all() or (np.abs(a[...,15:18][live])>tol).any()):
        raise ValueError("Invalid gate, command or arm rate")
    prior=np.zeros_like(a[...,6:8])
    prior[1:]=a[:-1,:,6:8]
    target=prior-np.clip(prior,-brake.SLEW,brake.SLEW)
    if (np.abs(a[...,2:4]-target)[gate]>tol).any():
        raise ValueError("Exit does not request deceleration")
    linear=np.abs(a[...,6]-a[...,8])>tol
    turn=np.abs(a[...,7]-a[...,9])>tol
    wheel=np.abs(a[...,10:12]-a[...,12:14]).max(2)>tol
    arm=np.abs(a[...,14])>tol
    request=(np.abs(a[...,24])>tol) | (np.abs(a[...,2:4]-a[...,0:2]).max(2)>tol)
    if (live & ~gate & (request|arm|linear|turn|wheel)).any():
        raise ValueError("Changed F before the measured trigger")
    actual=arm | ((linear|turn)&wheel)
    return np.stack([(x&live).sum(0) for x in (request,turn,wheel,actual,arm)],1)


def certify(path,heights,active,alarm_starts=None):
    with np.load(path) as z:
        a,ctrl,steps,starts = (z[k] for k in ("audit","ctrl","steps","branch_frame"))
        q,drop,tip = (z[k] for k in ("qpos","dropped","tipped"))
        servo=z["delta"]
    if (a.shape[:2]!=heights.shape[:2] or active.shape!=steps.shape
            or len(steps)!=heights.shape[1]):
        raise ValueError("Mismatched point history")
    expected = reconstruct(heights,starts if alarm_starts is None else alarm_starts,steps)
    audit(dict(audit=a),starts,steps)
    live = np.arange(len(a))[:,None]<steps
    if ((expected & (np.arange(len(a))[:,None]<starts)).any() or not np.array_equal(
            (a[...,22]>.5) & live,expected & active[None,:])):
        raise ValueError("Early, late or missing point response")
    def first(signal):
        ids=np.flatnonzero(signal)
        return int(ids[0]) if len(ids) else None
    rows=[]
    for j,n in enumerate(steps):
        t=first(expected[:n,j])
        actual=bool(active[j] and t is not None)
        drift=0.
        if actual:
            if t<=0:
                raise ValueError("Cannot confirm the previous servo command")
            drift=float(np.abs(ctrl[t:n,j,2:]-ctrl[t-1,j,2:]).max())
            if drift>1e-5:
                raise ValueError("Servo targets changed after the point alarm")
        fall=first(drop[:n,j])
        travel=None if fall is None else float(np.linalg.norm(np.diff(q[fall:n,j,:2],axis=0),axis=1).sum())
        response=(servo[:n,j]>1e-5) | (np.abs(a[:n,j,10:12]-a[:n,j,12:14]).max(1)>1e-5)
        effect=first(response)
        if effect is not None and (not actual or effect<t):
            raise ValueError("Unexpected physical command change before exit")
        rows.append(dict(alarm=t,activated=actual,drop=fall,tip=first(tip[:n,j]),
                   drift=drift,travel_after_drop_m=travel,effect=effect,
                   final_command=float(np.abs(a[n-1,j,6:8]).max()),
                   stopped_steps=int((np.abs(a[t:n,j,6:8]).max(1)<1e-6).sum()) if actual else 0,
                   guard_steps=int((np.abs(a[t:n,j,6:8]-a[t:n,j,2:4]).max(1)>1e-6).sum()) if actual else 0))
    return rows


@contextmanager
def controller(restored=False):
    cls = ResumeExit if restored else ExitF
    with patch.object(panel,"Control32",cls),patch.object(panel,"_audit",audit):
        yield
