"""v3.5.1. Inspect the distribution of simulated training outcomes, excluding tuning cases."""
from pathlib import Path
import sys
import torch

BASE = Path("harbor/runs/teacher-v35-local01")


def mine(path):
    files = sorted(path.glob("step*.rows.pt"))
    if not files:
        return
    rows = [torch.load(p,map_location="cpu",weights_only=True) for p in files]
    c = torch.cat([x["command"] for x in rows])
    scores = {k:torch.cat([r["scores"][k] for r in rows]) for k in rows[0]["scores"]}
    print(path.name,len(files),len(c),flush=True)
    for name,mask in dict(held=scores["held"],dual=scores["dual"],both=scores["dual"] & scores["held"],
                        long=scores["both"]>=10,cover=scores["skin80"],
                        steady=scores["static"] & scores["dual"]).items():
        if not mask.any():
            print(name,0)
            continue
        values = c[mask]
        stats = torch.quantile(values,torch.tensor([.25,.5,.75]),dim=0)
        print(name,len(values),round(float(scores["skin"][mask].mean()),4),
              "median",stats[1].numpy().round(4),"IQR",(stats[2]-stats[0]).numpy().round(4))
    priority = scores["skin"]*(scores["samples"]/18).clamp(0,1)*scores["held"]
    for i in priority.topk(5).indices:
        print(round(float(priority[i]),4),int(scores["both"][i]),int(scores["samples"][i]),
              c[i].numpy().round(4),"row",int(i))


if __name__=="__main__":
    torch.set_num_threads(1)
    for name in sys.argv[1:]:
        mine(BASE/name)
