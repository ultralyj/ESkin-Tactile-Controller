"""Reconcile optimizer windows and warnings with stages, including multi-job logs."""
from pathlib import Path
import ast
from collections import Counter,defaultdict
import json
import re
import sys

from .night_ledger import digest,inspect


WINDOWS = {"supervised","bounded_fit","fit_expanded_selector","fit_auxiliary","student_bc",
           "student_servo_bc","student_lift_bc","drive_student_bc","face_fit","full_student_bc",
           "transport_fit"}


def analyze(root):
    ledger = inspect(root,True)
    if ledger["unfinished"] or ledger["without_lock"]:
        raise ValueError("Expected all launchers closed")
    timings = defaultdict(list)
    warnings = Counter()
    logs = defaultdict(set)
    hashes = {}
    for path in sorted(root.glob("*.log")):
        last = None
        hashes[path.name] = digest(path)
        for line in path.read_text(encoding="utf8",errors="replace").splitlines():
            if line.startswith("{'version': '3.3.0'") and line.endswith("}"):
                try:
                    item = ast.literal_eval(line)
                except (SyntaxError,ValueError):
                    continue
                if "job" not in item or "heartbeat" not in item:
                    continue
                last = item["job"]
                logs[last].add(path.name)
                timings[last].append(item)
            if re.search("nefc overflow|ncon overflow|stack overflow",line):
                warnings[last or path.stem] += 1
    jobs = []
    temperature = []
    for stage in ledger["stages"]:
        tag = stage["job"]
        seq = sorted(timings[tag],key=lambda r:r["heartbeat"])
        temp = [r["temperature_c"] for r in seq if r.get("temperature_c") is not None]
        temperature.extend(temp)
        elapsed = sum(b["heartbeat"]-a["heartbeat"] for a,b in zip(seq,seq[1:])
                      if a["stage"] in WINDOWS)
        trained = bool(stage["student_supervised"]+stage["teacher_supervised"])
        if (elapsed>0)!=trained or (trained and seq[-1].get("finished")!=stage["finished"]):
            raise ValueError("Incomplete fit heartbeat history: "+tag)
        jobs.append(dict(job=tag,logs=sorted(logs[tag]),seconds=stage["seconds"],fit_s=elapsed,
                    role="student" if stage["student_supervised"] else "teacher" if trained else "other",
                    updates=stage["student_supervised"]+stage["teacher_supervised"],
                    warnings=warnings[tag],max_temp_c=max(temp,default=None)))
    return dict(version="3.3.13",test="sealed",source=digest(Path(__file__)),
                max_temp_c=max(temperature),constraint_warnings=dict(warnings),
                fit_seconds={role:sum(j["fit_s"] for j in jobs if j["role"]==role)
                             for role in ("teacher","student")},
                logs=hashes,jobs=jobs,missing_logs=[v["job"] for v in jobs if not v["logs"]])


if __name__=="__main__":
    base = Path(sys.argv[1])
    report = analyze(base)
    print({k:v for k,v in report.items() if k not in ("jobs","logs")})
    if sys.argv[2:]==["--write"]:
        with (base/"FIT_TIME.json").open("x",encoding="utf8") as f:
            json.dump(report,f,indent=2,allow_nan=False)
