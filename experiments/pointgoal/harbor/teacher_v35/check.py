"""Teacher v3.5.2. Read-only inspections of training and validators, stored by local time."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path("harbor/runs/teacher-v35-local01")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def inspect(root):
    setup = read(root/"setup.json")
    info = {"name":root.name,"stage":setup.get("stage","full")}
    finished = root/"finished.json"
    if finished.exists():
        info["finished"] = read(finished)
    if "heads" in setup:
        info["full"] = {file.stem:read(file)["totals"] for file in root.glob("[0-9]*.json")
                        if not file.name.endswith("-audit.json") and (root/(file.stem+"-audit.json")).exists()}
        return info
    steps = sorted(root.glob("step*.json"))
    val = sorted(root.glob("val*.json"))
    info["steps"] = len(steps)
    if steps:
        doc = read(steps[-1])
        info["train"] = doc
        info["weight_sha256"] = digest(steps[-1].with_suffix(".pt"))
        info["age_s"] = round(datetime.now().timestamp()-steps[-1].stat().st_mtime,1)
        if doc["iteration"] != len(steps) or doc["opt"]["replay_error"] > .0001 or doc["signature"]==doc["start"]:
            raise ValueError("missing updates, replay error or no weight changes")
    info["val"] = [read(p) for p in val[-3:]]
    return info


def main():
    now = datetime.now().astimezone()
    root = ROOT/"checks"
    root.mkdir(exist_ok=True)
    name = now.strftime("%Y%m%d-%H%M%S")
    thermal = root/(name+".txt")
    proc = subprocess.run(["nvidia-smi","-q","-d","TEMPERATURE,PERFORMANCE","-f",str(thermal)],check=False)
    therm = [l.strip() for l in thermal.read_text().splitlines() if
             "GPU Current Temp" in l or "Thermal Slowdown" in l] if not proc.returncode else []
    jobs = [inspect(p.parent) for p in sorted(ROOT.glob("*/setup.json"),key=lambda p:p.stat().st_mtime)]
    starts = read(ROOT/"start.json")
    t = dict(version="3.5.2",now=now.isoformat(),remaining_s=round(starts["end"]-now.timestamp()),
             disk_gib=round(shutil.disk_usage(ROOT).free/2**30,2),thermal=therm,
             updates=sum(j.get("steps",0) for j in jobs),jobs=jobs)
    with (root/(name+".json")).open("x",encoding="utf8") as f:
        json.dump(t,f,indent=1,allow_nan=False)
    print(name,t["remaining_s"],t["disk_gib"],t["updates"],therm)
    for j in jobs[-2:]:
        print(j["name"],j.get("steps"),j.get("age_s"),"done" if "finished" in j else "pending")
        if "full" in j:
            for k,v in list(j["full"].items())[-3:]:
                print(k,*(v[s] for s in ("n","clean","settled","coverage","skin80","joint","dropped","acted")))
        else:
            for v in j["val"]:
                m = v["metrics"]
                print("val",v["iteration"],*(m[s] for s in
                        ("held","static","dual","pooled_skin","skin80","drop","wrist","chassis","near","tail")))


if __name__=="__main__":
    main()
