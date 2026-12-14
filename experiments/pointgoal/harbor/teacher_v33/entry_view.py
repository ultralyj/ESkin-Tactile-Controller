"""3.3.9. Offline XY traces for the matched point-only controllers, with exact event times."""
from pathlib import Path
import json
import sys

import numpy as np

from .entry_audit import evaluate, events
from .night_ledger import digest, read

VERSION = "3.3.9"
HOP = 5


def when(mask):
    return np.where(mask.any(0), mask.argmax(0), -1)


def pack(file, audit, cases):
    result = audit["reports"][file.stem]
    if digest(file)!=result["sha"]:
        raise ValueError("Trace changed since audit")
    with np.load(file) as z:
        stat = {k:v.tolist() for k,v in evaluate(z).items()}
        if stat!=result["tick"]:
            raise ValueError("Misaligned replay")
        q, box, n = z["qpos"],z["box_pose_50hz"],z["steps"]
        if len(n)!=96:
            raise ValueError("Wrong development panel")
        active = np.arange(len(q))[:,None]<n
        ok, dual = events(z)
        arm = z["armor_impulse_Ns"]
        up = (arm[:,:,:2,1]+arm[:,:,2:4,1]>0).all(2)
        height = z["height_m"]
        extra = dict(dual_any=dual, lift=dual & up & (height>.05), wrist=z["wrist_end_N"]>0,
                     chassis=z["chassis_hit_50hz"]>0, drop=z["dropped"]>0, tip=z["tipped"]>0)
        stat.update({k:when(v & active).tolist() for k,v in extra.items()})
        ref = {k:z[k] for k in ("initial_qpos","task","size","goal","rotation","start","seed")}
        w,x,y,zq = q[:,:,3:7].transpose(2,0,1)
        yaw = np.arctan2(2*(w*zq+x*y),1-2*(y*y+zq*zq))
        angle = np.arctan2(box[:,:,6],box[:,:,3])
        traces = []
        for j,item in enumerate(cases):
            if (j!=item["case"] or item["task"]!=ref["task"][j]
                    or item["grasp_lifted"]!=(stat["lift"][j]>=0)
                    or any(item[f]!=(stat[k][j]>=0) for f,k in (
                        ("wrist","wrist"), ("chassis","chassis"), ("dropped","drop"), ("tipped","tip")))):
                raise ValueError("Corrupt case or event")
            t = np.unique(np.r_[np.arange(HOP-1,n[j],HOP), n[j]-1])
            series = np.stack((q[t,j,0],q[t,j,1],yaw[t,j],box[t,j,0],box[t,j,1],
                               angle[t,j],height[t,j]),1)
            if not np.isfinite(series).all():
                raise ValueError("Nonfinite poses")
            data = np.rint(1000*series).astype(int).tolist()
            traces.append(dict(frames=data,steps=int(n[j]),event={k:v[j] for k,v in stat.items()},
                       hit=item["success"],clean=item["clean_carry"],minimum=round(item["min_error_m"]*1000,2)))
    return ref, dict(rows=traces,summary=result["counts"]["all"])


def build(root, name):
    if name not in ("bc02","bc03","bc04","bc05","bc06","bc07"):
        raise ValueError("Only explicitly permitted student panels")
    audited = read(root/"entry-audits"/(name+".json"))
    end = read(root/(name+"-end.json"))
    if end["test"]!="sealed" or end["stage"]!="finished" or audited["job"]!=name:
        raise ValueError("Closed development results only")
    folder = root/name
    result = read(folder/"result.json")
    views = {}
    prior = None
    for model in result["ground"]:
        ref, stats = pack(folder/(model+".npz"),audited,read(folder/(model+".json")))
        if prior is None:
            prior = ref
        for k in ref:
            np.testing.assert_array_equal(ref[k],prior[k])
        views[model]=stats
    field = "development" if name=="bc02" else "dev"
    if not views or int(prior["seed"])!=result["plan"][field]:
        raise ValueError("Inconsistent student panel")
    return dict(version=VERSION, job=name, role="development", models=views, seed=int(prior["seed"]),
          hop=HOP, tasks=prior["task"].tolist(),
          sizes=np.rint(prior["size"]*1000).astype(int).tolist(),
          goals=np.rint(prior["goal"]*1000).astype(int).tolist())


def render(root,name):
    template=Path(__file__).with_name("entry_view.html").read_text(encoding="utf8")
    data=build(root,name)
    if template.count("__PANEL__")!=1:
        raise ValueError("Invalid view template")
    text=template.replace("__PANEL__",json.dumps(data,separators=(",",":"),allow_nan=False))
    path=root/("POINT_"+name.upper()+".html")
    with path.open("x",encoding="utf8") as f:
        f.write(text)
    print(path,len(data["models"]),len(text),digest(path))


if __name__=="__main__":
    root,name=sys.argv[1:]
    render(Path(root),name)
