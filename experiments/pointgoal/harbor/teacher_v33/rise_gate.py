"""P10. Check a small vertical command on verified training poses before replay."""
from pathlib import Path
import sys

import numpy as np
import torch

from . import grasp_width as width, transport_gate_points as prior
from .evidence import read, save
from .night_ledger import digest


VERSION = "3.3.12-P10"
CHECK = "rise-geometry.json"
TICKS = prior.AGE-prior.pm.HORIZON
MAX_M = .060
TOL_M = .002
MODES = ("park","again","rise","goal")
STEP = 1.e-5


def requests(cloud, mode):
    if mode not in MODES:
        raise ValueError("Unknown action")
    if cloud.ndim!=4 or tuple(cloud.shape[1:])!=(2,128,6) or not torch.isfinite(cloud).all():
        raise ValueError("Both point clouds must be finite")
    z = cloud[:,:,:,2]
    center = .5*(z.amax(2)+z.amin(2))
    amount = (center[:,1]-center[:,0]).clamp(0.,MAX_M)
    if mode=="rise":
        amount = torch.full_like(amount,MAX_M)
    return torch.where(width.engage(cloud)&(mode in MODES[2:]),amount,0.)


def solve(model,initial,amount,limits,rates):
    if (initial.ndim!=2 or initial.shape[1]!=12 or not len(initial) or amount.shape!=(len(initial),)
            or (amount<0.).any() or (amount>MAX_M+1.e-7).any() or not np.isfinite(initial).all()
            or not np.isfinite(amount).all() or limits.shape!=(12,2) or rates.shape!=(12,)
            or not (rates>0.).all() or not np.isfinite(limits).all()):
        raise ValueError("Invalid reference, displacement or calibration")
    q = initial.astype(np.float64).copy()
    zero = model.points(q)
    current = zero.copy()
    span = np.linalg.norm(zero[:,0]-zero[:,1],axis=1)
    allowed = np.ones(len(q),bool)
    history = []
    peak = np.zeros((len(q),4))
    for i in range(TICKS):
        target = zero.copy()
        target[:,:,2] += amount[:,None]*((i+1)/TICKS)
        deriv = []
        for joint in range(3):
            test = q.copy()
            # The two arm chains are independent with respect to these joints.
            test[:,[joint,joint+6]] += STEP
            deriv.append((model.points(test)-current)/STEP)
        jac = np.stack(deriv,axis=-1)
        valid = np.abs(np.linalg.det(jac))>1.e-9
        allowed &= valid.all(1)
        jac[~valid] = np.eye(3)
        delta = np.linalg.solve(jac,(target-current)[...,None])[...,0]
        candidate = q.copy()
        candidate.reshape(-1,2,6)[:,:,:3] += delta
        slew = np.max(np.abs(candidate-q)/(.020*rates[None,:]),axis=1)
        in_range = ((candidate>=limits[:,0])&(candidate<=limits[:,1])).all(1)
        allowed &= (slew<=1.) & in_range & np.isfinite(candidate).all(1)
        q = np.where(allowed[:,None],candidate,initial)
        current = model.points(q)
        xy = np.linalg.norm(current[:,:,:2]-zero[:,:,:2],axis=2).max(1)
        gap = np.abs(np.linalg.norm(current[:,0]-current[:,1],axis=1)-span)
        z_err = np.abs(current[:,:,2]-target[:,:,2]).max(1)
        peak = np.maximum(peak,np.stack((xy,gap,z_err,slew),axis=1))
        allowed &= (peak[:,:3]<TOL_M).all(1)
        history.append(q.copy())
    schedule = np.stack(history,axis=0)
    schedule[:,~allowed] = initial[~allowed]
    return schedule.astype(np.float32),allowed,peak


def gate(results):
    count = sum(r["n"] for r in results.values())
    accept = sum(r["valid"] for r in results.values())
    return bool(count>0 and accept>=.95*count and len(results)==4
                and all(r["n"]>0 and r["valid"]>=.90*r["n"] for r in results.values()))


def validate(root):
    gatefile = root/prior.CHECK
    report = read(gatefile)
    conf = read(root/"bc07"/"protocol.json")
    if (not report["passed"] or report!=prior.inspect(root) or report["test"]!="sealed"
            or conf!=read(root/"bc07"/"result.json")["plan"]):
        raise ValueError("Training profiles or servo settings changed")
    model = width.Pads()
    pools = {}
    for k,info in report["pools"].items():
        rows = info["entries"]
        ids = [a["source"] for a in rows]
        start = [a["stop"]+prior.pm.HORIZON-1 for a in rows]
        with np.load(root/k/"ground.npz") as z:
            x = z["ctrl"][start,ids,2:]
        _,ok,peak = solve(model,x,np.full(len(rows),MAX_M),np.array(conf["limits"]),np.array(conf["rates"]))
        pools[k] = dict(n=len(rows),valid=int(ok.sum()),rejected=np.asarray(ids)[~ok].tolist(),
                    peak_valid=peak[ok].max(0).tolist() if ok.any() else [])
    return dict(version=VERSION,role="training_only",test="sealed",passed=gate(pools),pools=pools,
                teacher=digest(gatefile),calibration=digest(root/"bc07"/"protocol.json"),ticks=TICKS,
                lift_m=MAX_M,geometry_m=TOL_M,model=digest(Path(width.__file__)),code=digest(Path(__file__)))


if __name__=="__main__":
    root = Path(sys.argv[1])
    torch.set_num_threads(2)
    out = root/CHECK
    if out.exists():
        raise ValueError("Prior gate is immutable")
    doc = validate(root)
    save(out,doc)
    print(doc["passed"],doc["pools"])
