"""3.3.6-P1. Recover safe lifting demonstrations from the unmodified F pass."""
import numpy as np
import torch

from harbor.pointgoal.core import sha
from tacdex.armor_metrics import GROUPS
from .evidence import save
from .learn import save as save_weights
from .point_demos import INPUTS, WIDTH, pack
from .fork_air import Turns


VERSION="3.3.6-P1"
STEPS=750
STABLE=25


def qualified(trace):
    size=min(len(trace["done"]),STEPS)
    arm=trace["armor_impulse_Ns"][:size]
    load=arm[:,:,:2]+arm[:,:,2:4]
    height=trace["height_m"][:size]
    dual=(load[:,:,0]>2e-5).all(2)
    supported=dual & (load[:,:,1]>0).all(2) & (height>.05)
    landed=np.maximum.accumulate(height>.05,0)&(height<.012)
    landed[1:] |= (arm[1:,:,GROUPS.index("ground"),0]>0)&np.maximum.accumulate(height[:-1]>.05,0)
    events=(trace["chassis_hit_50hz"][:size].astype(bool)|(trace["wrist_end_N"][:size]>0)
            |trace["tipped"][:size].astype(bool)|trace["dropped"][:size].astype(bool)|landed)
    bad=np.maximum.accumulate(events,0)
    ok={}
    count=np.zeros(height.shape[1],dtype=np.int32)
    alive=np.ones_like(count,dtype=bool)
    for t in range(size):
        count=np.where(supported[t],count+1,0)
        hit=(count==STABLE)&~bad[t]&alive
        for j in np.flatnonzero(hit):
            ok[int(j)]=t+1
        alive &= ~hit & ~trace["done"][t].astype(bool)
    return sorted(ok.items())


class Capture(Turns):
    """Read only the already cached observation. Never request an extra sensor draw."""
    def __init__(self,env,nets):
        super().__init__(env,nets)
        self.inputs=torch.empty((STEPS,len(env.ids),WIDTH-14),device=env.device,dtype=torch.float16)

    def capture(self,t,bank,c,active,old):
        if t<STEPS:
            if c.env.cached is None:
                raise ValueError("Expected the existing observation cache")
            self.inputs[t].copy_(pack(c.env.cached))
        return super().capture(t,bank,c,active,old)

    def export(self,dest,trace,seed,role):
        if role not in ("benchmark_only","train"):
            raise ValueError("Do not use a verification pool")
        keys=qualified(trace)
        if not keys:
            raise ValueError("No safe sustained-lift prefixes")
        index=[]
        offset=0
        for col,count in keys:
            index.append(dict(source=col,length=count,offset=offset))
            offset+=count
        t=np.concatenate([np.arange(n) for j,n in keys])
        j=np.concatenate([np.full(n,k) for k,n in keys])
        on=self.inputs.device
        y=torch.from_numpy(trace["applied_action_50hz"][t,j]).half()
        data=self.inputs[torch.as_tensor(t,device=on),torch.as_tensor(j,device=on)].cpu()
        del self.inputs
        previous=list(INPUTS)[1]
        if previous!="proprio" or data.shape!=(len(t),WIDTH-14):
            raise ValueError("Student sensor schema changed")
        prev=data[:,1536+33:1536+47]
        if (not torch.isfinite(data).all() or not torch.isfinite(y).all() or prev[t==0].any()
                or not torch.equal(prev[t>0],torch.from_numpy(trace["applied_action_50hz"][t[t>0]-1,j[t>0]]).half())):
            raise ValueError("Observation time or command mismatch")
        path=dest/"lift.pt"
        save_weights(path,torch.cat((data,y),1))
        save(dest/"lift.json",dict(version=VERSION,seed=seed,role=role,stage="lift_only",inputs=INPUTS,
              stable_steps=STABLE,limit=STEPS,frequency=50,scenes=len(keys),frames=len(t),index=index,
              sha=sha(path),test="sealed"))
        return len(keys),len(t)
