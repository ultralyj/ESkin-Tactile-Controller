"""3.3.7-D1. Distinguish a lost object from bilateral redistribution in simulation.

This changes only the first impending post-turn exit. It cannot reopen a parked
controller. It never changes the true load stream or the scoring criteria.
"""
from contextlib import contextmanager
from unittest.mock import patch

import torch

from harbor.teacher22.authority_model import wheel_commands
from tacdex.cartesian import protect_chassis
from . import brake, panel

VERSION = "3.3.7-D1"
LIMIT = 25
MIN_NORMAL = .50
MIN_LOAD = .75
MAX_LOAD = 1.35
MIN_HEIGHT = .08
CHANNELS = ("normal","support","height","good","begin","extend","force_park","effect","closing")
FILES = ["load_shift.py","brake.py","hold.py","policy.py","panel.py","turn.py",
         "turn_check.py","capacity.py","night.py","stress.py","PLAN.md"]


class Grace:
    def __init__(self,ids):
        self.ticks = torch.zeros_like(ids)
        self.steady = torch.zeros_like(ids)
        self.seen = self.ticks.bool()
        self.open = self.ticks.bool()

    def manage(self,enabled,phase,parked,raw,loss,normal,load,height):
        good = (phase & ~parked & (normal>MIN_NORMAL) & (load>=MIN_LOAD)
                & (load<=MAX_LOAD) & (height>=MIN_HEIGHT))
        self.steady = torch.where(good,self.steady+1,0)
        begin = enabled & ~self.seen & ~raw & (loss==4) & (self.steady>=5)
        self.seen |= begin
        active=self.open | begin
        closing=active & (~good | (self.ticks>=LIMIT))
        self.open=active & ~closing
        extend=self.open & ~raw
        self.ticks+=self.open.long()
        return good,begin,extend,closing & ~raw,closing


class LoadShift(brake.Braked):
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        self.grace=Grace(self.env.ids)
        self.test=torch.zeros_like(self.used)
        self.trial=None
        self.entry=None
        self.weight_dt=None

    def act(self,obs,choices=None):
        if self.trial is None:
            raise ValueError("Missing independent support audit")
        env=self.env
        # Bank.restore installs each source mass after constructing the controller.
        if self.weight_dt is None:
            self.weight_dt=env.p.fields["body_mass"][:,env.p.box]*abs(env.p.host.opt.gravity[2])
            self.weight_dt=self.weight_dt*env.cfg["dt"]*env.cfg["decimation"]
        raw=self.loaded
        arm=env.p.armor.tensor[:,:2]+env.p.armor.tensor[:,2:4]
        normal=arm[:,:,0].amin(1)/self.weight_dt
        load=arm[:,:,1].sum(1)/self.weight_dt
        height=obs["cloud"][:,0,:,2].amin(1)+.25
        good,begin,extend,stop,closing=self.grace.manage(
            self.test,self.phase,self.braking,raw,self.loss,normal,load,height)
        # Compare the first changed command to exactly what the 3.3.4 brake
        # would request from the same state, before any branch can diverge.
        ctrl=env.p.ctrl[:,2:]
        lo,hi=env.p.limits.unbind(1)
        offset=ctrl-env.ready
        arms=(offset/torch.where(offset>=0,hi-env.ready,env.ready-lo)).clamp(-1.,1.)
        adjust=obs["grasp_adjust"]
        prior=brake.decelerate(obs["proprio"][:,-2:])
        drive=protect_chassis(torch.cat((arms,prior),1),adjust)[:,12:]
        old_wheels=wheel_commands(env,torch.cat((arms,drive),1),adjust)
        self.entry=torch.cat((old_wheels,ctrl),1)
        self.begin=begin
        self.trial[self.local_step].copy_(torch.stack(
            (normal,load,height,good,begin,extend,stop,torch.zeros_like(load),closing),1))
        self.loss=torch.where(stop,4,self.loss)
        self.loaded=raw | extend
        cmd=super().act(obs,choices)
        self.loaded=raw
        return cmd

    def after(self,actual,done):
        change=(self.env.p.ctrl-self.entry).abs().amax(1)
        self.trial[self.local_step,:,7]=torch.where(self.begin,change,0.)
        return super().after(actual,done)


@contextmanager
def controller():
    with patch.object(panel,"Control32",LoadShift),patch.object(panel,"_audit",brake.audit):
        yield
