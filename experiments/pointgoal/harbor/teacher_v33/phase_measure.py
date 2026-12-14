"""3.3.11-P6. Compare a causal cloud-only approach event to the observed wheel stop.

The timing of the wheel stop and first bilateral contact are audit/target labels.
They are not inputs to the student. All trajectory measurements are train-only.
"""
from pathlib import Path
import sys

import numpy as np
import torch

from harbor.pointgoal.core import sha
from . import face_measure as fm
from .evidence import read, save
from .learn import load, save as save_weights

VERSION = "3.3.11-P6"
CACHE = "phase-training"
WARM = 70
HORIZON = 128
LIMITS = dict(min_gap_m=.380, max_gap_m=.410, bearing_rad=.018, face_rad=.070,
              altitude_m=.035, consecutive=2, earliest=WARM)


def measure(cloud):
    x, floor, _, _ = fm.inputs(cloud)
    points = cloud[:,0,:,2].half().float()
    height = points.amax(1) - points.amin(1)
    # Distance to box center minus the half-depth of the nearest facing side.
    return torch.stack((x[:,2]-x[:,14]/5, x[:,3], x[:,11], floor, x[:,15]*.4,
                        height, x[:,14]*.4),1)


def near(sensor):
    if sensor.ndim!=2 or sensor.shape[1]!=7:
        raise ValueError("Need measured gap, two angles, floor and dimensions")
    gap, bearing, face, floor = sensor[:,:4].unbind(1)
    return ((gap>=LIMITS["min_gap_m"]) & (gap<=LIMITS["max_gap_m"])
            & (bearing.abs()<LIMITS["bearing_rad"]) & (face.abs()<LIMITS["face_rad"])
            & (floor.abs()<LIMITS["altitude_m"]))


def trigger(sensor):
    hit = near(sensor)
    hit[:WARM] = False
    ids = torch.where(hit[1:] & hit[:-1])[0]
    return int(ids[0])+1 if len(ids) else -1


def stopped(commands):
    if commands.ndim!=2 or commands.shape[1]!=2 or not np.isfinite(commands).all():
        raise ValueError("Missing verified wheel commands")
    quiet = (np.abs(commands)<1.e-5).all(1)
    starts = np.flatnonzero(quiet[3:] & quiet[2:-1] & quiet[1:-2] & quiet[:-3])
    return int(starts[0]) if len(starts) else -1


def rows(root, job):
    meta, info = fm.identity(root,job)
    raw = load(root/job/"lift.pt")
    if len(raw)!=info["frames"]:
        raise ValueError("Truncated student observations")
    with np.load(root/job/"ground.npz") as z:
        command, ctrl, impulse = z["applied_action_50hz"], z["ctrl"], z["armor_impulse_Ns"]
    x = torch.cat([measure(b[:,:1536].reshape(-1,2,128,6)) for b in raw.split(256)])
    if not torch.isfinite(x).all():
        raise ValueError("Nonfinite cloud measurement")
    entries, conditions, trajectories = [], [], []
    end = 0
    for item in meta["index"]:
        offset, n, src = item["offset"], item["length"], item["source"]
        if offset!=end or not torch.equal(raw[offset:offset+n,-14:],torch.from_numpy(command[:n,src]).half()):
            raise ValueError("Mismatched observations or targets")
        end += n
        sensor = x[offset:end]
        t = trigger(sensor)
        zero = stopped(command[:n,src,12:])
        support = impulse[:n,src]
        dual = ((support[:,:2,0]+support[:,2:4,0])>2.e-5).all(1)
        if not dual.any() or zero<WARM+10 or zero+HORIZON>n:
            raise ValueError("Incomplete approach, grasp or dual support")
        a = int(dual.argmax())
        entries.append(dict(source=src, n=n, stop=zero, first=t, dual=a,
                       diff=t-zero if t>=0 else None, after_stop=a-zero))
        # One training example per episode, no overlapping train/dev segments.
        # Use only the actual sensor observation at reference time for regression.
        conditions.append(sensor[zero])
        q = torch.from_numpy(ctrl[:n,src,2:])
        trajectories.append(torch.cat((q[:WARM],q[zero-10:zero-9],q[zero:zero+HORIZON])))
    if len(entries)!=info["episodes"] or end!=len(raw):
        raise ValueError("Incomplete train-only table")
    y = torch.stack(trajectories)
    if not torch.isfinite(y).all() or y.shape!=(len(entries), WARM+1+HORIZON,12):
        raise ValueError("Incomplete joint profiles")
    summary = audit(entries)
    return dict(x=torch.stack(conditions),y=y), dict(seed=info["seed"],entries=entries,
           input_sha=info["hashes"], verifier=sha(root/fm.prefix_audit.CHECKS/(job+".json")),
           summary=summary)


def audit(entries):
    if not entries or len({r["source"] for r in entries})!=len(entries):
        raise ValueError("Incomplete or repeated sources")
    n = len(entries)
    lag = [r["after_stop"] for r in entries]
    offsets = [r["diff"] for r in entries if r["diff"] is not None]
    valid = sum(abs(v)<=6 for v in offsets)
    return dict(n=n, matched=len(offsets), within_six=valid,
                lag_ticks=[min(lag),float(np.median(lag)),max(lag)],
                differences=np.quantile(offsets,[0,.05,.5,.95,1]).tolist() if offsets else [],
                passed=bool(len(offsets)>=.95*n and valid>=.9*n and min(lag)>=80 and max(lag)<=95))


def source():
    return dict(**fm.code(), timing=sha(Path(__file__)))


@torch.inference_mode()
def prepare(root):
    target = root/CACHE
    if target.exists():
        raise ValueError("Do not overwrite a timing audit")
    registered = read(root/fm.CACHE/"verified.json")
    table, check = fm.fast_gate.authorized(root)
    if (registered["guard"]!=check or not registered["passed"] or registered["code"]!=fm.code()
            or registered["test"]!="sealed" or len(fm.SOURCES)!=4):
        raise ValueError("Unverified sensors or action")
    target.mkdir()
    results = {}
    for job in fm.SOURCES:
        values, report = rows(root,job)
        spec = registered["sources"][job]
        if (spec["seed"]!=report["seed"] or report["seed"] not in table["info"]["pools"]
                or spec["sources"]!=[r["source"] for r in report["entries"]]):
            raise ValueError("Training source changed")
        path = target/(job+".pt")
        save_weights(path,values)
        check_values = load(path)
        if any(not torch.equal(check_values[k],v) for k,v in values.items()):
            raise ValueError("Inconsistent replay cache")
        results[job] = dict(**report,sha=sha(path))
        print(job,report["summary"],flush=True)
    save(target/"verified.json",dict(version=VERSION,code=source(),role="train_only",test="sealed",
         thresholds=LIMITS,horizon=HORIZON,gate=check,jobs=results,supervised_updates=0,
         passed=all(r["summary"]["passed"] for r in results.values())))


if __name__=="__main__":
    torch.set_num_threads(2)
    prepare(Path(sys.argv[1]))
