"""3.3.8. Rebuild local wall-time accounting and evidence links from closed jobs."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import hashlib
import json
import re
import sys

ZONE=timezone(timedelta(hours=8))
VERSION="3.3.8"
END=1797210000


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        while chunk:=f.read(1024*1024):
            h.update(chunk)
    return h.hexdigest()


def stamp(value):
    return datetime.fromtimestamp(value,ZONE).isoformat(timespec="seconds")


def inspect(root,full=False):
    items=[]
    locks=sorted(f.stem for f in root.glob("*.lock"))
    for f in root.glob("*-end.json"):
        r=read(f)
        key=r["job"]
        if (f.name!=key+"-end.json" or r["stage"] not in ("stopped","failed","finished")
                or r["deadline"]!=END or r["test"]!="sealed" or r["finished"]<r["start"]
                or r["limit"]>END or r["start"]>=END):
            raise ValueError("Unexpected stage record: "+key)
        archive=root/"source"/key
        manifest=archive/"hashes.json"
        if manifest.exists():
            for name,h in read(manifest).items():
                if Path(name).name!=name or digest(archive/name)!=h:
                    raise ValueError("Source archive changed: "+key+"/"+name)
        files={}
        for filename in ("fit.json","fitted.json","summary.json","result.json","protocol.json",
                         "plan.json","spec.json","sample.json","collected.json"):
            path=root/key/filename
            if path.is_file():
                files[filename]=digest(path)
        temp=[]
        log=root/(key+".log")
        if log.is_file():
            temp=[int(k) for k in re.findall(r"'temperature_c': (\d+)",log.read_text(
                encoding="utf-8",errors="replace"))]
        status=r.get("result",r.get("error",""))
        teacher=int(r["supervised_updates"])-int(r.get("student_updates",0))
        student=int(r.get("student_updates",0))
        if teacher<0 or student<0:
            raise ValueError("Invalid update counts")
        item=dict(job=key,start=r["start"],finished=r["finished"],
              start_cst=stamp(r["start"]),end_cst=stamp(r["finished"]),
              seconds=r["finished"]-r["start"],stage=r["stage"],result=status,
              teacher_supervised=teacher,student_supervised=student,ppo=int(r["ppo_updates"]),
              status_sha=digest(f),reports_sha=files,source_manifest=digest(manifest) if manifest.exists() else None,
              max_recorded_temperature_c=max(temp,default=None))
        if full:
            for fn in ("summary.json","result.json","fit.json"):
                doc=root/key/fn
                if doc.is_file():
                    blob=read(doc)
                    if (isinstance(blob,dict) and blob.get("test") not in (None,"sealed")
                            and (key,fn,blob["test"])!=("parity01","result.json","tests/parity.py")):
                        raise ValueError("Unexpected split marker: "+key+"/"+fn)
                    if (isinstance(blob,dict) and r["stage"]=="finished"
                            and "supervised_updates" in blob and blob["supervised_updates"]!=r["supervised_updates"]):
                        raise ValueError("Inconsistent gradient count: "+key)
        items.append(item)
    items.sort(key=lambda x:x["start"])
    if not items:
        raise ValueError("No closed stages")
    if len(set(x["job"] for x in items))!=len(items):
        raise ValueError("Repeated stage ID")
    previous=items[0]["start"]
    elapsed=0.
    for r in items:
        elapsed+=max(0.,r["finished"]-max(previous,r["start"]))
        previous=max(r["finished"],previous)
    start=items[0]["start"]
    closed=set(r["job"] for r in items)
    return dict(version=VERSION,window_start=stamp(start),last_closed=stamp(previous),cutoff=stamp(END),
                window_seconds=previous-start,closed_stage_seconds=elapsed,after_cutoff_s=max(0.,previous-END),
                closed_count=len(items),unfinished=sorted(set(locks)-closed),without_lock=sorted(closed-set(locks)),
                failed=[x["job"] for x in items if x["stage"]=="failed"],
                stopped=[x["job"] for x in items if x["stage"]=="stopped"],
                no_source_copy=[x["job"] for x in items if x["source_manifest"] is None],
                counts={k:sum(i[k] for i in items) for k in ("teacher_supervised","student_supervised","ppo")},
                interpretation="Closed stage union includes simulation, validation, monitoring and thermal pauses; no GPU kernel timing.",
                stages=items)


def links(root):
    missing=[]
    pattern=r"\]\(([^)]+)\)"
    for path in root.glob("*.md"):
        for name in re.findall(pattern,path.read_text(encoding="utf-8")):
            if name.startswith(("https://","http://","#")):
                continue
            if not (root/name.split("#")[0]).exists():
                missing.append([path.name,name])
    return missing


def main():
    root=Path(sys.argv[1])
    report=inspect(root,True)
    report["missing_links"]=links(root)
    print(json.dumps({k:v for k,v in report.items() if k!="stages"},ensure_ascii=False))
    if "--write" in sys.argv:
        if report["unfinished"] or report["missing_links"] or report["without_lock"]:
            raise ValueError("Unfinished stages or invalid links")
        with (root/"RUN_LEDGER.json").open("x",encoding="utf-8") as out:
            json.dump(report,out,ensure_ascii=False,indent=2)
            out.write("\n")


if __name__=="__main__":
    main()
