"""3.3.12-P9. Descriptive held-out contrasts, with no effect on model admission."""
from pathlib import Path
import sys

import numpy as np
import torch

from harbor.pointgoal import core
from . import transport_fit_points as fit
from .evidence import read,save
from .learn import load


def aggregate(rows,group):
    if group!="all":
        rows = [r for r in rows if r["source_kind"]==group]
    n = [r["length"] for r in rows]
    if not n or min(n)<=0:
        raise ValueError("Need usable motion frames")
    out = dict(n=len(n),frames=sum(n))
    for key in ("whole","beginning"):
        labels = ("anchors","combined","park","blind")
        values = np.array([[r[key][label] for label in labels] for r in rows])
        weights = n if key=="whole" else np.minimum(n,25)
        micro = np.average(values,axis=0,weights=weights)
        macro = values.mean(0)
        out[key] = dict(frame_mean=dict(zip(labels,micro.tolist(),strict=True)),
                        scene_mean=dict(zip(labels,macro.tolist(),strict=True)),
                        lower_by_channel=(values[:,1]<values[:,0]).sum(0).tolist(),
                        both_lower=int((values[:,1]<values[:,0]).all(1).sum()),
                        both_higher=int((values[:,1]>values[:,0]).all(1).sum()))
    return out


@torch.inference_mode()
def study(root):
    folder = root/fit.JOB
    verification = read(root/(fit.JOB+"-recheck.json"))
    output = root/"transport-contrasts.json"
    report = read(folder/"result.json")
    if (verification["fit"]!=core.sha(folder/"result.json") or verification["admitted"]!=list(fit.RECIPES)
            or report["plan"]["gate"]!=core.sha(root/fit.gate.CHECK)
            or output.exists() or report["test"]!="sealed"):
        raise ValueError("Incompatible or unverified model comparison")
    pools = read(root/fit.gate.CHECK)["pools"]
    rows = []
    for job,pool in pools.items():
        path = folder/(job+".pt")
        if core.sha(path)!=report["manifest"][job]["sha"]:
            raise ValueError("Modified source")
        data = load(path)
        command = data["y"]
        errors = {"park":command.abs()}
        for arm in fit.RECIPES:
            model = fit.Policy().eval()
            key = arm+"-"+job
            current = folder/(key+".pt")
            check = report["folds"][key]
            if core.sha(current)!=check["sha"] or check["held"]!=job or check["recipe"]!=arm:
                raise ValueError("Contaminated comparison")
            model.load_state_dict(load(current)["model"],strict=True)
            errors[arm] = (model(data["x"])-command).abs()
            if arm=="combined":
                errors["blind"] = (model(data["blank"])-command).abs()
            torch.testing.assert_close(errors[arm].mean(0),torch.tensor(
                verification["results"][key]["mae"]),atol=1.e-5,rtol=1.e-5)
        i = 0
        for entry in pool["entries"]:
            length = entry["rows"]
            if not length:
                continue
            end = i+length
            if not (data["extra"][i:end]==entry["extra"]).all():
                raise ValueError("Mixed episode")
            def score(stop):
                return {k:val[i:stop].mean(0).tolist() for k,val in errors.items()}
            rows.append(dict(pool=job,source=entry["source"],length=length,
                        source_kind="turn" if entry["extra"] else "original",
                        whole=score(end),beginning=score(min(i+25,end))))
            i = end
        if i!=len(command):
            raise ValueError("Incorrect held-out length")
    totals = {k:aggregate(rows,k) for k in ("all","original","turn")}
    save(output,dict(version=fit.VERSION,role="training_pool_holdouts_only",test="sealed",
        fit=verification["fit"],code=core.sha(Path(__file__)),totals=totals,rows=rows))
    for name,r in totals.items():
        print(name,r["n"],r["frames"])
        for w in ("whole","beginning"):
            print(w,r[w]["lower_by_channel"],r[w]["both_lower"],
                  np.round([r[w]["scene_mean"][k] for k in fit.RECIPES],5).tolist())


if __name__=="__main__":
    torch.set_num_threads(2)
    study(Path(sys.argv[1]))
