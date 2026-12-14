"""3.3.4-P1. Reconstruct 50 Hz skin geometry using only approved training episodes."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

from harbor.pointgoal.core import sha
from . import point_probe, touch_audit
from .bounded_gate import authorized
from .evidence import save

VERSION="3.3.4-P1"


def contact_stats(x,flag,index,root):
    n=len(x)
    obs,target=point_probe.split_batch(x.float())
    prev=obs["proprio"][:,-14:]
    touch=obs["skin"][:,:42].reshape(-1,2,21).amax(2)>0
    fresh=(obs["skin"][:,42]>0)&(obs["skin"][:,43]<=.1)
    dual=torch.zeros(n,dtype=torch.bool)
    held=dual.clone()
    with np.load(root/"ground.npz") as z:
        arms=torch.from_numpy(z["armor_impulse_Ns"])
        height=torch.from_numpy(z["height_m"])
        executed=torch.from_numpy(z["applied_action_50hz"])
    for row in index:
        a,j,k=row["offset"],row["source"],row["count"]
        if (not torch.equal(prev[a+1:a+k],target[a:a+k-1])
                or not torch.equal(target[a:a+k],executed[:k,j].half().float())):
            raise ValueError("Current/previous command mismatch")
        load=arms[:k-1,j,:2]+arms[:k-1,j,2:4]
        both=(load[:,:,0]>2e-5).all(1)
        dual[a+1:a+k]=both
        held[a+1:a+k]=both&(load[:,:,1]>0).all(1)&(height[:k-1,j]>.05)
    delta=(target-prev).abs()
    result={}
    for name,mask in (("all",torch.ones_like(flag)),("dual",dual),("supported",held),
                      ("servo",flag),("nontrivial",delta.amax(1)>.02)):
        if not mask.any():
            raise ValueError("Unexpected empty exposure group: "+name)
        result[name]=dict(n=int(mask.sum()),ready=int(fresh[mask].sum()),
            touch_any=int(touch[mask].any(1).sum()),touch_both=int(touch[mask].all(1).sum()),
            dual=int(dual[mask].sum()),supported=int(held[mask].sum()),
            previous_mae=float(delta[mask].mean()))
    return result


def run(root,name,pool):
    if pool not in point_probe.STREAMS:
        raise ValueError("Unknown pool")
    data,index,flag,_,info=point_probe.dataset(root,name,pool,"gate04",authorized(root,"gate04"))
    extra=contact_stats(data,flag,index,root/name)
    def audited(base,job):
        if base!=root or job!=name:
            raise ValueError("Wrong input")
        return data,flag,dict(index=index,pool=pool,sha=info["data_sha"])
    def save_verified(path,report):
        if report["intervention_touch"]!=extra["servo"]["touch_any"] or report["changed"]["n"]!=int(flag.sum()):
            raise ValueError("Geometry event mismatch")
        report.update(version=VERSION,source=name,wrapper_sha=sha(Path(__file__)),role="training_only",
                      test="sealed",stride=1,student=extra,previous_and_target_verified=True)
        save(path,report)
    with (patch.object(touch_audit,"STRIDE",1),patch.object(touch_audit,"audit_file",audited),
          patch.object(touch_audit,"save",save_verified)):
        touch_audit.verify(root,name)


if __name__=="__main__":
    root,name,pool=sys.argv[1:]
    torch.set_num_threads(2)
    run(Path(root),name,pool)
