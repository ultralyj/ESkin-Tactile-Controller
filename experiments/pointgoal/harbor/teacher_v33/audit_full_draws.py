"""3.3.6-P4.1. CPU replay of the deterministically seeded label sampler, never read by a model."""
from pathlib import Path
import sys

import torch

from harbor.pointgoal import core
from . import point_full as train
from .evidence import read, save
from .learn import load


def membership(root,plan):
    shared = root/"points04a"
    common = load(shared/"servo_changed.pt")
    if (len(common)!=plan["shared_old"] or common.dtype!=torch.bool
            or core.sha(shared/"servo_changed.pt")!=read(shared/"summary.json")["mask_sha"]):
        raise ValueError("Changed historical examples")
    masks,keep = [common.long()],[torch.ones_like(common)]
    sizes = []
    for job in train.more_points.JOBS:
        info = plan["records"][job]
        m = load(root/job/"servo_changed.pt")
        labels = read(root/job/"summary.json")
        if (core.sha(root/job/"servo_changed.pt")!=labels["evidence"]["servo_changed.pt"]
                or core.sha(root/job/"index.json")!=labels["evidence"]["index.json"]
                or info["report_sha"]!=core.sha(root/job/"summary.json")
                or len(m)!=info["rows"] or int(m.sum())!=info["changed"]):
            raise ValueError("Unknown training frames")
        pivot = torch.cat([torch.full((v["count"],),bool(v["mode"])) for v in read(root/job/"index.json")])
        if pivot.shape!=m.shape or (m&~pivot).any() or int(pivot.sum())!=info["pivot_rows"]:
            raise ValueError("Unverified active frame")
        masks.append(pivot.long()*2+m.long())
        keep.append(~pivot)
        sizes.append(info["kept_prefix_rows"])
    whole = torch.cat(masks)
    return dict(anchors=whole[torch.cat(keep)],rescues=whole),sizes


def run(root):
    path = root/"bc05"
    r = read(path/"result.json")
    plan = r["plan"]
    dest = root/"bc05-sampling.json"
    if (read(root/"bc05-end.json")["stage"]!="finished" or r["student_updates"]!=4*train.bc.STEPS
            or plan["steps"]!=2048 or plan["batch"]!=256 or plan!=read(path/"protocol.json")
            or r["test"]!="sealed" or dest.exists()):
        raise ValueError("Only audit these completed training arms once")
    for name in ("point_full.py","point_lift.py"):
        if plan["files"][name]!=core.sha(Path(__file__).with_name(name)):
            raise ValueError("Changed sampling logic")
    masks,sizes = membership(root,plan)
    samples = {}
    for key,fit in r["fit"].items():
        arm = fit["recipe"]
        n = len(masks[arm])
        if fit["batches"]!=plan["steps"] or n!=plan["full_rows"][arm] or fit["perturbed"]:
            raise ValueError("Unexpected fit length or inputs")
        rng = torch.Generator().manual_seed(fit["seed"])
        rows = []
        for _ in range(fit["batches"]):
            rows.append(torch.randint(n,(128,),generator=rng))
            for count in sizes:
                torch.randint(count,(32,),generator=rng)
        ids = torch.cat(rows)
        labels = masks[arm][ids]
        changed = (labels==1)|(labels==3)
        samples[key] = dict(total=len(ids)*2,full=len(ids),old_change=int((labels==1).sum()),
                    new_turn_trajectory=int((labels>=2).sum()),new_change=int((labels==3).sum()),
                    changed=int(changed.sum()),share=float(changed.sum())/(len(ids)*2),
                    unique_new_change=int(ids[labels==3].unique().numel()))
        print(key,samples[key])
    save(dest,dict(version=train.VERSION,role="sampling_reconstruction",test="sealed",samples=samples,
         summary=core.sha(path/"result.json"),code=core.sha(Path(__file__))))


if __name__=="__main__":
    torch.set_num_threads(2)
    run(Path(sys.argv[1]))
