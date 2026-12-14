"""3.5.5. One local GPU worker at a time. Run from the project root."""
from datetime import datetime
import json
import os
import shutil
import subprocess
import sys
import time
import traceback

from .check import ROOT, read, digest
from .curriculum import BOUNDARIES, VERSION, choose, options, proposal, score, skin_rank, motion_rank


def capture():
    start = read(ROOT/"start.json")["end"] - 28800
    slot = int((time.time()-start)//900)
    if not 3<=slot<=32:
        return
    path = ROOT/f"slot-{slot:02d}.log"
    if not path.exists():
        with path.open("xb") as f:
            subprocess.run([sys.executable,"-m","harbor.teacher_v35.check"],
                           stdout=f,stderr=subprocess.STDOUT,check=False)


def write(path, data):
    tmp = path.with_suffix(".writing")
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=1,allow_nan=False),encoding="utf8")
    tmp.replace(path)


def log(action, **kw):
    doc = dict(time=datetime.now().astimezone().isoformat(),version=VERSION,
               pid=os.getpid(),action=action,**kw)
    with (ROOT/"events.jsonl").open("a",encoding="utf8") as f:
        print(json.dumps(doc,ensure_ascii=False),file=f)
    write(ROOT/"active.json",doc)
    print(doc,flush=True)


def verify(name):
    out = ROOT/name/"verify.json"
    if out.exists():
        return
    path = ROOT/name/"cpu.log"
    with path.open("wb") as f:
        proc = subprocess.run([sys.executable,"-m","harbor.teacher_v35.verify",name],
                              stdout=f,stderr=subprocess.STDOUT)
    proc.check_returncode()
    text = path.read_text(encoding="utf8",errors="replace")
    result = json.JSONDecoder().raw_decode(text,text.index('{\n "version"'))[0]
    if read(ROOT/name/"finished.json")["updates"]!=result["updates"]:
        raise ValueError("mismatched update count")
    write(out,result)
    log("verified",name=name,updates=result["updates"],candidates=len(result["checkpoints"]))


def launch(kind,name,cfg):
    if shutil.disk_usage(ROOT).free < 9*2**30:
        raise RuntimeError("disk reserve")
    resume = kind=="full" and name=="final" and (ROOT/name).exists()
    if (ROOT/name).exists() and not resume:
        raise FileExistsError(name)
    config = ROOT/(name+".json")
    if config.exists():
        if read(config)!=cfg:
            raise ValueError("different existing configuration")
    else:
        write(config,cfg)
    log("launch",name=name,kind=kind,config=cfg)
    with (ROOT/(name+".log")).open("ab" if resume else "xb") as f:
        p = subprocess.Popen([sys.executable,"-u","-m","harbor.teacher_v35."+kind,name],
                             stdout=f,stderr=subprocess.STDOUT)
        log("running",name=name,child=p.pid)
        last = 0
        while p.poll() is None:
            time.sleep(5)
            try:
                capture()
            except OSError as exc:
                print("snapshot:",exc,flush=True)
            stop = ROOT/name/"finish"
            if not stop.parent.is_dir() or stop.exists():
                continue
            reason = None
            if (ROOT/"pause").exists():
                reason = "operator pause"
            elif kind=="train" and time.time()>=cfg["until"]:
                reason = "stage time limit"
            elif kind=="train":
                vals = sorted((ROOT/name).glob("val[0-9]*.json"))
                if len(vals)>last:
                    last = len(vals)
                    docs = [read(v) for v in vals]
                    ranks = [score(cfg["stage"],d["metrics"]) for d in docs]
                    contact = [skin_rank(d["metrics"]) for d in docs]
                    motion = [motion_rank(cfg["stage"],d["metrics"]) for d in docs]
                    log("dev",name=name,child=p.pid,step=docs[-1]["iteration"],
                        rank=ranks[-1],best=max(ranks),best_contact=max(contact),
                        best_motion=max(motion),metrics=docs[-1]["metrics"])
                    if len(vals)>=4 and all(max(v[-2:])<=max(v[:-2]) for v in (ranks,contact,motion)):
                        reason = "no improvement at two successive validations"
                    if len(vals)>=4 and max(ranks)==ranks[-1] and ranks[-1]>ranks[0]:
                        log("continue",name=name,child=p.pid,score=ranks[-1])
            if reason and not stop.exists():
                stop.write_text(VERSION+" "+reason,encoding="utf8")
                log("change",name=name,child=p.pid,reason=reason)
    log("exit",name=name,code=p.returncode)
    if p.returncode!=0:
        raise RuntimeError("child failed: "+name)
    if kind=="train":
        verify(name)
    elif (ROOT/name/"complete.json").exists():
        subprocess.run([sys.executable,"-m","harbor.teacher_v35.results",name],check=True)


def plan():
    end = read(ROOT/"start.json")["end"]
    begin = end-8*3600
    for stage,minute in enumerate(BOUNDARIES,1):
        until = begin+minute*60
        label = "abcd"[stage-1]
        while time.time()<until and not (ROOT/"pause").exists():
            index = 1
            while (ROOT/f"{label}{index:02d}").exists():
                index += 1
            left = until-time.time()
            if left < (290,370,510,780)[stage-1] and options(stage):
                break
            name,cfg = proposal(stage,index,until)
            if (ROOT/(name+".json")).exists():
                cfg = read(ROOT/(name+".json"))
                if cfg.get("until",until)>until:
                    raise ValueError("preset exceeds stage time")
            launch("train",name,cfg)
        if (ROOT/"pause").exists():
            return
        if not options(stage):
            raise RuntimeError(f"no qualified checkpoints in stage {stage}")
        log("stage",stage=stage,selected=choose(stage),contact=choose(stage,1),motion=choose(stage,2))
        if stage==2 and not (ROOT/"pilot").exists() and time.time()<begin+192*60:
            launch("full","pilot",dict(version=VERSION,heads=choose(stage),seeds=[457100],
                                       modes=["F","candidate","zero","again"]))
    if (ROOT/"pause").exists():
        return
    frozen = ROOT/"frozen.json"
    if not frozen.exists():
        heads = choose(4)
        write(frozen,dict(version=VERSION,time=datetime.now().astimezone().isoformat(),
                          heads=heads,hashes={h:digest(ROOT/h) for h in heads},
                          modes=["F","candidate","zero","again"],seeds=list(range(459100,459120))))
    config = read(frozen)
    for path,sha in config["hashes"].items():
        if digest(ROOT/path)!=sha:
            raise ValueError("frozen weights changed")
    if time.time()<end-415 and not (ROOT/"final/finish").exists():
        launch("full","final",config)
    summary = ROOT/"final/summary.json"
    stats = read(summary) if summary.exists() else {}
    log("closed",audited_seeds=stats.get("seeds",[]),all_pass=stats.get("all_cases_pass"),
        remaining_seconds=round(end-time.time()),requested_pools=len(config["seeds"]))


def main():
    import msvcrt
    with (ROOT/"watch.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        for setup in sorted(ROOT.glob("*/setup.json")):
            if setup.parent.name!="final" and not (setup.parent/"finished.json").exists():
                raise RuntimeError(f"review unfinished process before continuing: {setup}")
            if "stage" in read(setup):
                verify(setup.parent.name)
        try:
            plan()
        except Exception:
            log("failure",detail=traceback.format_exc())
            raise
        if (ROOT/"pause").exists():
            log("paused")


if __name__=="__main__":
    main()
