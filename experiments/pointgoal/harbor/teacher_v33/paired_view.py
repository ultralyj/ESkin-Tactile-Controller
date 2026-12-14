"""Static inspector for post-grasp interventions. Raw rollouts are never modified."""
from pathlib import Path
import json
import sys

import numpy as np

from .night_ledger import digest, read
from . import student_support


ROOTS = ("bc11","bc12")
SEEDS = ("433101","433202")
LABELS = {"bc11":("park","repeat","anchors","combined"),"bc12":("park","again","rise","goal")}


def encode(part, rows, check, j, switched, tech, k, name):
    n = int(part["steps"][k])
    bad = check["ticks"]["bad"][k]
    onset = check["ticks"]["support"][k]
    half = -1
    if tech and name in ("anchors","combined"):
        detail = next((r for r in tech["details"] if r["case"]==j),None)
        if j in tech["robust_half"]:
            if detail is None or not detail["moved"]<detail["half"]<detail["end"]:
                raise ValueError("Invalid half marker")
            half = int(detail["half"])
    drop = np.flatnonzero(part["dropped"][:n,k])
    fell = int(drop[0]) if len(drop) else -1
    if bool(rows[j]["dropped"]) != (fell!=-1):
        raise ValueError("Drop label mismatch")
    watch = max(0,switched-25)
    best = int(part["error_m"][watch:n,k].argmin())+watch
    saved = sorted(set(range(watch,n,5))|{t for t in (switched-1,switched,switched+16,switched+17,
                       bad,onset,half,fell,best,n-1) if watch<=t<n})
    seq = []
    goal = part["goal"][k]
    ref = part["box_pose_50hz"][switched-1,k,:3]
    for t in saved:
        z = part["box_pose_50hz"][t,k,:3]-ref
        seq.append([t-switched,*np.rint(z[:2]*1000).astype(int).tolist(),
                    round(float(part["height_m"][t,k])*1000,1),
                    round(float(part["error_m"][t,k])*1000,2)])
    def relative(t):
        return int(t-switched) if t>=0 else None
    if tech and "robust_half" in tech:
        status = ("确认过半" if half>=0 else "实移未过半" if j in tech["air_moved"] else
                  "实移" if j in tech["physical"] else "未确认实移" if j in tech["matched"] else
                  "前缀不符" if j in tech["issued"] else "未启动")
    elif tech:
        status = ("持续救回" if j in tech["recovered"] else "明显抬高" if j in tech["up"] else
                  "已介入" if j in tech["active"] else "保持")
    else:
        status = "停车对照"
    return dict(name=name,status=status,seq=seq,goal=np.rint((goal-ref)[:2]*1000).astype(int).tolist(),
                drop=relative(fell),bad=relative(bad),half=relative(half),onset=relative(onset),
                best=relative(best),clean=bool(rows[j]["clean_carry"]),hit=bool(rows[j]["success"]),
                touch=bool(rows[j]["chassis"]),last=j in [int(part["source"][u]) for u in
                      check["cases"]["still_supported"]])


def collect(root,job,seed):
    folder = root/job/seed
    doc = read(folder/"result.json")
    summary = read(root/job/"result.json")
    proof = read(root/(job+"-recheck.json"))
    if (summary["test"]!="sealed" or proof["summary"]!=digest(root/job/"result.json")
            or proof["check"][seed]!=digest(folder/"result.json")
            or doc.get("fork_sha",doc.get("sha"))!=digest(folder/"fork.npz")):
        raise ValueError("Unverified fork")
    with np.load(folder/"fork.npz") as z:
        data = {k:z[k] for k in ("source","branch_frame","steps","height_m","error_m","goal",
                 "box_pose_50hz","armor_impulse_Ns","wrist_end_N","chassis_hit_50hz",
                 "dropped","tipped","task","load_groups")}
    src = data["source"][::4].tolist()
    if len(set(src))!=len(src) or not np.array_equal(np.repeat(src,4),data["source"]):
        raise ValueError("Misaligned replay")
    cases = {j:dict(id=j,task=str(data["task"][4*i]),at=int(data["branch_frame"][4*i]),
                    arms=[]) for i,j in enumerate(src)}
    for lane,name in enumerate(LABELS[job]):
        part = {k:(v if k=="load_groups" else v[lane::4] if k in ("source","branch_frame","steps","task","goal")
                   else v[:,lane::4]) for k,v in data.items()}
        rows = doc["scores" if job=="bc11" else "cases"][name]
        reduced = [dict(rows[j],case=i) for i,j in enumerate(src)]
        check = student_support.measure(part,reduced,part["branch_frame"]-128)
        for i,j in enumerate(src):
            case = cases[j]
            item = encode(part,rows,check,j,case["at"],doc["effects"].get(name),i,name)
            if lane and case["arms"][0]["goal"]!=item["goal"]:
                raise ValueError("Initial pose differs across interventions")
            case["arms"].append(item)
    return list(cases.values())


def build(root,final):
    payload = {}
    for job in ROOTS:
        if job=="bc12" and not (root/(job+"-recheck.json")).exists():
            continue
        named = read(root/job/"result.json")["results"]
        payload[job] = {k:collect(root,job,k) for k in SEEDS if k in named}
    html = Path(__file__).with_name("paired_view.html").read_text(encoding="utf8")
    data = json.dumps(payload,allow_nan=False,separators=(",",":"),ensure_ascii=False)
    if html.count("__RECORDED__")!=1 or "bc11" not in payload:
        raise ValueError("Invalid template or missing fork")
    file = root/"PAIR_REPLAY.html" if final else root/"tmp"/"pair-draft.html"
    with file.open("x" if final else "w",encoding="utf8") as f:
        f.write(html.replace("__RECORDED__",data))
    print(file,len(data),{job:[len(cases) for cases in v.values()] for job,v in payload.items()})


if __name__=="__main__":
    build(Path(sys.argv[1]),sys.argv[2:]==["--final"])
