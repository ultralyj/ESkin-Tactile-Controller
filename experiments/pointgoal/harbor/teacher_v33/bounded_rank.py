"""3.3.4-R1. Fit only fresh, independently verified bounded-pivot responses."""
from pathlib import Path
import sys

import torch

from harbor.pointgoal.core import sha
from . import approach, brake, ranker
from .bounded_gate import authorized
from .bounded_study import ARCHIVE, hashes
from .evidence import read, save, MIN_TRAIN
from .learn import load, save as save_weights
from .night import Run
from .turn import NAMES


FILES = ARCHIVE+["bounded_gate.py","bounded_rank.py","ranker.py","approach.py","learn.py"]


class Bounded(approach.Approach):
    def rank(self,x):
        gain, harm, anchor = self(x).sigmoid().unbind(1)
        value = (gain*(1.-anchor)-.8*harm).masked_fill(~brake.permitted(x),-2.)
        return value[:,None].expand(-1,5).masked_fill(~self.allowed,-2.)


def fit_fold(x,y,allowed,seed,check):
    # The three logit heads use the same bounded features. Only the new, verified
    # admissible range is used for prediction and for threshold calibration.
    fitted, loss = approach.fit_fold(x,y,allowed,seed,check)
    model = Bounded().to(x.device)
    model.load_state_dict(fitted.state_dict(),strict=True)
    return model.eval(),loss


def tensors(root,gate):
    rows = authorized(root,gate)
    x, y, cases = [], [], []
    tables = {}
    for item in rows:
        name = item["job"]
        if name not in tables:
            folder = root/name
            values = load(folder/"x.pt")
            records = read(folder/"screen.json")
            if values.shape != (len(records),2,len(NAMES)):
                raise ValueError("Wrong train feature dimensions")
            tables[name] = {r["index"]:(r,z) for r,z in zip(records,values,strict=True)}
        row, inputs = tables[name][item["index"]]
        if row["source"] != item["source"] or row["age"] != item["age"]:
            raise ValueError("Incorrect state alignment")
        trials = row["trials"]
        acted = [i for i,t in enumerate(trials) if t["presented"]]
        if not acted:
            if item["positive"]:
                raise ValueError("Positive without actuator")
            continue
        first = acted[0]
        harm = any(t["presented"] and (t["new_events"] or t["lost"]) for t in trials)
        anchor = item["stage"]=="stable" or any(t["base_hit"] or t["control"] or t["sham"] for t in trials)
        if item["positive"] and (harm or anchor or not all(t["win"] for t in trials)):
            raise ValueError("Ambiguous positive")
        x.append(inputs[first])
        y.append([0,int(item["positive"]),0,0,0,0,int(harm),0,0,0,int(anchor)])
        cases.append([item["seed"],item["source"],first])
    data = torch.stack(x)
    targets = torch.tensor(y,dtype=data.dtype)
    if (not torch.isfinite(data).all() or not brake.permitted(data).all()
            or targets[:,1].sum() < MIN_TRAIN or not targets[:,10].any()):
        raise ValueError("Insufficient or unverified bounded labels")
    meta = dict(gate=gate, pools=sorted(set(c[0] for c in cases)), rows=len(data), before_filter=len(rows),
                sources=cases, positive=int(targets[:,1].sum()), counts=targets.sum(0).long().tolist(),
                allowed=approach.ONLY_PIVOT, features=NAMES, test="sealed", version=brake.VERSION,
                labels_sha=sha(root/(gate+"-registered")/"training.json"), action_sha=hashes())
    return data, targets, meta


def identity():
    return {name:sha(Path(__file__).with_name(name)) for name in
            ["bounded_rank.py","approach.py","ranker.py","brake.py","hold.py","turn.py"]}


def restore(path,device):
    obj = load(path)
    if (obj["version"] != brake.VERSION or tuple(obj["features"]) != NAMES
            or obj["identity"] != identity() or obj["seed"] not in ranker.SEEDS):
        raise ValueError("Incompatible model or turn inputs")
    net = Bounded()
    net.load_state_dict(obj["model"],strict=True)
    if (net.allowed.tolist() != approach.ONLY_PIVOT or not 0 < float(net.cut) < 1.101
            or not all(torch.isfinite(p).all() for p in net.parameters())):
        raise ValueError("Invalid action or score")
    return net.eval().to(device), obj["seed"]


def models(path,device):
    fit = read(path/"fit.json")
    if (fit["version"] != brake.VERSION or fit["info"]["action_sha"] != hashes()
            or fit["models"] != list(ranker.MODEL_FILES)):
        raise ValueError("Inconsistent model inputs")
    result=[]
    for name,seed in zip(ranker.MODEL_FILES,ranker.SEEDS,strict=True):
        if fit["results"][name]["sha"] != sha(path/name):
            raise ValueError("Modified model")
        model,actual=restore(path/name,device)
        if actual != seed:
            raise ValueError("Incorrect initialization")
        result.append(model)
    return result,fit


def train(run,gate):
    run.status(stage="checking_new_action_gate", gate=gate)
    x,y,meta = tensors(run.root,gate)
    folder = run.root/run.name
    folder.mkdir()
    run.archive(FILES)
    save(folder/"training_sources.json",meta)
    x,y=x.cuda(),y.cuda()
    run.status(stage="bounded_fit", controller_version=brake.VERSION, rows=len(x),
               positives=meta["positive"], gpu=torch.cuda.get_device_name())
    updates=0
    details={}
    for file,seed in zip(ranker.MODEL_FILES,ranker.SEEDS,strict=True):
        net, report, proof = ranker.fit_one(x,y,meta,seed,run.check,fit_fold)
        path = folder/file
        save_weights(path, dict(model=net.state_dict(), features=NAMES, identity=identity(),
                     version=brake.VERSION, seed=seed, gate=gate, labels_sha=meta["labels_sha"]))
        save_weights(folder/(file+".folds"), proof)
        loaded,_ = restore(path,"cpu")
        with torch.no_grad():
            torch.testing.assert_close(loaded.rank(x.cpu()),net.rank(x.cpu()),rtol=0,atol=0)
        details[file] = {**report, "sha":sha(path)}
        updates+=report["supervised_updates"]
        run.status(supervised_updates=updates, seed=seed, calibrated=report["out_of_fold"])
    save(folder/"fit.json",dict(version=brake.VERSION, gate=gate, info=meta, models=list(ranker.MODEL_FILES),
                               results=details, supervised_updates=updates, ppo_updates=0, test="sealed"))
    models(folder,"cpu")
    return "bounded_models_saved"


if __name__ == "__main__":
    root,job,gate = sys.argv[1:]
    Run(root,job,900).execute(train,gate)
