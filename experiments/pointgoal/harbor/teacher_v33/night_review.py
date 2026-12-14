"""3.3.13. Assemble the overnight review from sealed local artifacts without touching the runs."""
from pathlib import Path
import json
import re
import sys

from .night_ledger import read,digest,inspect


def category(stage):
    name = stage["job"]
    if stage["teacher_supervised"]:
        return "教师拟合"
    if stage["student_supervised"]:
        return "学生拟合与复验"
    if name.startswith(("fall","fault","corner","shift")):
        return "故障诊断"
    if name.startswith(("bc","handoff")):
        return "学生动作检查"
    if name.startswith(("policy","check","ground","air","learn")):
        return "教师策略复验"
    if name.startswith(("full","points","demos")):
        return "示范导出"
    return "动作检查与采样"


def student(root,job):
    ref = root/"support-audits"/(job+".json")
    if not ref.is_file():
        return None
    summaries = read(ref)
    if summaries["study"]!=digest(root/job/"result.json") or summaries["test"]!="sealed":
        raise ValueError("Student panel changed")
    result = []
    for key,v in summaries["results"].items():
        result.append(dict(name=key,counts=v["counts"]))
    return result


def data(root,final):
    source = inspect(root,True)
    effort = read(root/"FIT_TIME.json")
    if (any(digest(root/k)!=v for k,v in effort["logs"].items()) or effort["missing_logs"]
            or [r["job"] for r in effort["jobs"]]!=[r["job"] for r in source["stages"]]):
        raise ValueError("Training history or time windows changed")
    if final:
        ledger = read(root/"RUN_LEDGER.json")
        if any(ledger[k]!=value for k,value in source.items()) or source["unfinished"] or ledger["missing_links"]:
            raise ValueError("Unclosed experiment")
    logs = []
    for line in (root/"OVERNIGHT.md").read_text(encoding="utf8").splitlines():
        if re.match(r"^\| \d{2}:\d{2} \|",line):
            when,seen,action = (v.strip() for v in line.strip("|").split("|"))
            if when in [r[0] for r in logs]:
                raise ValueError("Duplicate time")
            logs.append([when,seen,action])
    agenda = [f"{((1395+15*i)//60)%24:02d}:{(1395+15*i)%60:02d}" for i in range(40)]
    if [row[0] for row in logs]!=agenda[:len(logs)] or (final and len(logs)!=40):
        raise ValueError("Check the overnight journal")
    stages = []
    for stage in source["stages"]:
        name = stage["job"]
        file = next((f"{name}/"+file for file in ("result.json","summary.json","fit.json","plan.json",
                            "spec.json") if (root/name/file).is_file()),name+"-end.json")
        if stage["stage"]=="failed" and (root/(name+".err")).is_file():
            file = name+".err"
        stages.append(dict(name=name,group=category(stage),state=stage["stage"],link=file,
            start=stage["start_cst"][11:19],end=stage["end_cst"][11:19],duration=stage["seconds"],
            count=stage["student_supervised"]+stage["teacher_supervised"],temp=stage["max_recorded_temperature_c"],
            warning=effort["constraint_warnings"].get(name,0),result=stage["result"]))
    teacher = [read(root/("compare"+key+"-3.json"))["summary"] for key in ("04","06")]
    demos = [read(root/"full-audits"/(k+".json")) for k in ("full01b","full02","full03","full04")]
    action = read(root/"verify06/result.json")["confirmation"]
    successes = sum(len(read(root/k/"result.json")["positive"]) for k in ("more01","more02","more03","resume04"))
    elapsed = sum(s["duration"] for s in stages if s["name"] in ("more01","more02","more03","more04","resume04"))
    if successes!=95 or len(demos)!=4 or action["clean"]!=[[27,50],[27,50]]:
        raise ValueError("Unexpected sample or confirmation count")
    panels = {k:student(root,k) for k in ("bc07","bc05","bc06","bc02","bc10")}
    evidence = {k:v for k,v in panels.items() if v}
    if any(k not in evidence for k in ("bc07","bc05","bc06","bc02")):
        raise ValueError("Missing source for student comparison")
    return dict(logs=logs,stages=stages,updates=source["counts"],teacher=teacher,students=evidence,
            demos=sum(e["scenes"] for e in demos),active=sum(len(e["active"]) for e in demos),
            frames=sum(e["rows"] for e in demos),rate=successes*3600./elapsed,seconds=source["closed_stage_seconds"],
            last=source["last_closed"][11:19],final=final)


def render(root,final):
    doc = data(root,final)
    template = Path(__file__).with_name("night_review.html").read_text(encoding="utf8")
    if template.count("__REVIEW__")!=1:
        raise ValueError("Invalid HTML template")
    payload = json.dumps(doc,ensure_ascii=False,separators=(",",":"),allow_nan=False)
    page = template.replace("__REVIEW__",payload.replace("</","<\\/"))
    path = root/"REVIEW.html" if final else root/"tmp"/"night-review-draft.html"
    with path.open("x" if final else "w",encoding="utf8") as out:
        out.write(page)
    print(path,len(doc["stages"]),len(doc["logs"]),list(doc["students"]),doc["rate"])


if __name__=="__main__":
    render(Path(sys.argv[1]),sys.argv[2:]==["--final"])
