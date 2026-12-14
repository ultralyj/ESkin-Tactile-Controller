"""Causal sensor readout for the 70 preparation ticks, held out by train pool."""
from pathlib import Path
import sys

import torch

from harbor.pointgoal.core import sha
from . import phase_measure as pm,phase_profiles as pp,phase_replay as replay
from .evidence import read,save
from .learn import load


@torch.inference_mode()
def ready(root):
    destination = root/"phase-ready.json"
    if destination.exists():
        raise ValueError("Closed readout")
    _,report = pp.validate(root)
    items,source = pp.verified(root)
    timing = read(root/pm.CACHE/"verified.json")
    protocol = read(root/"bc03"/"protocol.json")
    if report["inputs"]!=source or protocol["gate"]!=timing["gate"]:
        raise ValueError("Changes to accepted sources")
    home = torch.tensor(protocol["home"])
    limits = torch.tensor(protocol["limits"])
    rates = torch.tensor(protocol["rates"])
    out = {}
    for name,data in items.items():
        # Use the same cross-fit and never access another pool's development screen.
        coef = pp.fit([v for k,v in items.items() if k!=name])
        meta = read(root/name/"lift.json")
        raw = load(root/name/"lift.pt")
        keys = torch.tensor([v["offset"] for v in meta["index"]])[:,None]+torch.arange(pm.WARM)
        rows = raw[keys.flatten(),:1536]
        del raw
        observed = torch.cat([pm.measure(b.reshape(-1,2,128,6)) for b in rows.split(256)])
        basis = pp.basis(observed,True).reshape(len(keys),pm.WARM,-1)
        reference = data["y"][:,:pm.WARM]
        average = coef["average"][None,:pm.WARM].expand_as(reference)
        estimated = (basis[:,:,:,None]*coef["prepare"][None,:pm.WARM]).sum(2)
        if not torch.isfinite(estimated).all():
            raise ValueError("Nonfinite arm reference")
        group = {}
        for tag,values in (("average",average),("conditioned",estimated)):
            q = replay.slew(values,home.expand(len(keys),-1),rates)
            q = q.clamp(limits[:,0],limits[:,1])
            diff = (q-reference).abs()
            group[tag] = dict(mae_rad=float(diff.mean()),last_mae_rad=float(diff[:,-1].mean()),
                              peak_rad=float(diff.max()),ticks=len(keys)*pm.WARM)
        print(name,group,flush=True)
        out[name] = group
    save(destination,dict(version=pm.VERSION,source=source,steps=pm.WARM,code=sha(Path(__file__)),
         role="offline_training_observation_replay",test="sealed",supervised_updates=0,jobs=out))


if __name__=="__main__":
    torch.set_num_threads(2)
    ready(Path(sys.argv[1]))
