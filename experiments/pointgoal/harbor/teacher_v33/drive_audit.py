"""3.3.6-P3. Repeat only drive history, freezing all observations from training.

This is an offline sensitivity test. A changed base command in a physical
simulator changes future observations, so this cannot be scored as a rollout.
"""
from pathlib import Path
import sys

import torch

from harbor.pointgoal.core import sha
from harbor.pointgoal.student import PointGoalModel, student_config
from . import point_probe as bc, point_servo as servo, servo_targets as targets
from .evidence import read, save


VERSION = "3.3.6-P3"
LENGTH = 250
RANGES = ((0,1),(1,20),(20,100),(100,200),(200,250))


def cpu_actor():
    cfg = student_config(2)
    cfg["actor"].pop("class_name")
    obs = {k:torch.zeros((2,*shape)) for k,shape in bc.INPUTS.items()}
    return PointGoalModel(obs,cfg["obs_groups"],"actor",14,**cfg["actor"])


def prefix(root):
    plan,_,home,limits = targets.calibration(root)
    meta = plan["train"]
    if meta["job"]!="points04a" or meta["pool"]!="batch00" or meta["scenes"]!=63:
        raise ValueError("Original training records required")
    rows,index,flags,_,info = bc.dataset(root,meta["job"],meta["pool"],plan["gate"],
                                        bc.authorized(root,plan["gate"]))
    if info!=meta or min(r["count"] for r in index)<LENGTH:
        raise ValueError("Unverified or truncated demonstrations")
    raw,_,proof = targets.reencode(root,meta,rows,index,flags,home,limits)
    if proof != read(root/targets.LEDGER/"verified.json")["train"]:
        raise ValueError("Inconsistent joint encoding")
    ids = torch.tensor([a["offset"] for a in index])[None,:]+torch.arange(LENGTH)[:,None]
    return raw[ids].contiguous(),torch.tensor(proof["rates"]),meta


def with_previous(obs,value):
    return {**obs,"proprio":torch.cat((obs["proprio"][:,:-2],value),1)}


@torch.inference_mode()
def test(model, rows):
    model.eval()
    n = rows.shape[1]
    state = rows.new_zeros((n,2))
    history = []
    def action(obs):
        out = model(obs)
        return bc.limit_student_action(out.clamp(-1,1),obs["cloud"])[:,-2:]
    for step in rows:
        x,y = bc.split_batch(step)
        expected = y[:,-2:]
        prev = x["proprio"][:,-2:]
        z = action(x)
        no_history = action(with_previous(x,torch.zeros_like(prev)))
        state = action(with_previous(x,state))
        # Preserve both linked point sets and the time index when permuting sources.
        alt = model({**x,"cloud":x["cloud"].roll(7,0)})
        shuffled = bc.limit_student_action(alt.clamp(-1,1),x["cloud"])[:,-2:]
        history.append(torch.stack((expected,prev,z,no_history,state,shuffled),1))
    series = torch.stack(history)
    if not torch.isfinite(series).all() or series[0,:,1].any() or not torch.equal(series[0,:,2],series[0,:,4]):
        raise ValueError("Uncontrolled change in initial state")
    output = []
    for a,b in RANGES:
        truth,prev,one,zero,feedback,shuffled = series[a:b].flatten(0,1).unbind(1)
        def error(x,y=truth):
            return (x-y).abs().mean(0).tolist()
        nonzero = truth[:,1].abs()>.5
        def agree(x):
            return int(((x[:,1]*truth[:,1]>0)&nonzero).sum())
        output.append(dict(start=a,end=b,rows=len(one),one_step=error(one),copy=error(prev),
            zero_history=error(zero),feedback=error(feedback),cloud_shift=error(shuffled,one),
            turns=int(nonzero.sum()),sign=agree(one),feedback_sign=agree(feedback)))
    return output


def audit(root, job):
    dest = root/("drive-audit-"+job+".json")
    if dest.exists():
        raise ValueError("Already checked")
    rows,rates,meta = prefix(root)
    folder = root/job
    method = read(folder/"result.json")
    if (method["test"]!="sealed" or method["ppo_updates"]
            or read(root/(job+"-end.json"))["stage"]!="finished"):
        raise ValueError("Unfinished or unverified study")
    report = dict(version=VERSION,source=meta,study=job,role="training_diagnostic_only",
                  code=sha(Path(__file__)),test="sealed",models={})
    actor = cpu_actor()
    if job=="bc02":
        names = ("velocity",)
        def model(path,seed,name):
            return servo.bind(actor,path,rates)
    elif job=="bc03":
        from . import point_lift as lift
        names = lift.FITS
        def model(path,seed,name):
            bounds = torch.tensor(method["plan"]["bounds"])
            return lift.bind(actor,path,seed,name,rates,bounds,method["plan"],method["fit"])
    else:
        raise ValueError("Unknown encoding")
    for seed in bc.SEEDS:
        for name in names:
            key = f"{seed}-{name}"
            path = folder/(key+".pt")
            if sha(path)!=method["fit"][key]["sha"]:
                raise ValueError("Checkpoint changed")
            result = test(model(path,seed,name),rows)
            report["models"][key] = dict(sha=sha(path), windows=result)
            print(key,[(r["start"],round(r["one_step"][1],3),round(r["feedback"][1],3))
                       for r in result])
    save(dest,report)


if __name__=="__main__":
    torch.set_num_threads(2)
    root,job = sys.argv[1:]
    audit(Path(root),job)
