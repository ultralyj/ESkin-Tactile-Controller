"""PointGoal 3.2.1 local overnight. One GPU, frozen splits, gated progression."""
import gc
import os
from pathlib import Path
import shutil
import sys
import time
import traceback
from datetime import datetime

import torch
from harbor.pointgoal.core import read, write_json, sha

DEV = 361213
HOLDS = [371213,381213,391213]
SEEDS = [421303+i*100 for i in range(40)]
ROOT = Path(sys.argv[1])
START = time.time()
END = float(sys.argv[2])
state = dict(version="3.2.1", pid=os.getpid(), start=START, deadline=END,
             stage="setup", updates=0, test="sealed", teacher="303-F")
last = 0.
limit = END


def status(**values):
    global last
    last = time.time()
    state.update(values, heartbeat=last, local=datetime.now().isoformat(timespec="seconds"))
    write_json(ROOT/"status.json", state)
    print(state, flush=True)


def check():
    if time.time() >= limit or (ROOT/"STOP").exists():
        raise TimeoutError("stage deadline or local stop")
    if time.time()-last >= 60:
        if shutil.disk_usage(ROOT).free < 12*1024**3:
            raise RuntimeError("Less than 12 GiB free")
        status()


def cleanup():
    gc.collect()
    torch.cuda.empty_cache()


def archive():
    dest = ROOT/"source"
    dest.mkdir(exist_ok=True)
    hashes = {}
    for path in Path(__file__).parent.iterdir():
        if state["stage"]=="setup" and path.name in ("panel.py","learn.py","review.py"):
            continue
        if path.suffix in (".py",".md"):
            target = dest/path.name
            if target.exists() and sha(target)!=sha(path):
                raise RuntimeError("Source changed mid-run: "+path.name)
            shutil.copyfile(path,target)
            hashes[path.name]=sha(path)
    write_json(ROOT/"source.json",hashes)


def finish(reason):
    status(stage="finished", result=reason, finished=time.time())
    write_json(ROOT/"finished.json", state)


def main():
    global limit
    from . import panel
    assert all(len(read(ROOT/f"pre{n}.json"))==3 for n in (128,256,512))
    archive()
    write_json(ROOT/"spec.json",dict(**state,dev=DEV,holds=HOLDS,seeds=SEEDS, device=torch.cuda.get_device_name(),
               limit_hours=10, min_positive_sources=12, n=256, horizon=24))
    blocked = set()
    write_json(ROOT/"blocked.json",[])
    limit = min(END,time.time()+7200)
    count = 0
    costs = []
    for i,seed in enumerate(SEEDS):
        check()
        if costs and limit-time.time() < max(costs)*1.15+30:
            break
        start = time.time()
        dest = ROOT/f"batch{i:02d}"
        dest.mkdir()
        status(stage="P1_collect", batch=i, seed=seed, positive_sources=count)
        shutil.copyfile(Path(panel.__file__),dest/"collection_source.py")
        panel.collect(dest,seed,check)
        cleanup()
        status(stage="P1_search")
        import importlib
        importlib.reload(panel)
        shutil.copyfile(Path(panel.__file__),dest/"search_source.py")
        result = panel.search(dest,check)
        cleanup()
        blocked.update(result["blocked"])
        write_json(ROOT/"blocked.json",sorted(blocked))
        count = sum(len({r["source"] for r in read(p) if r["stage"]!="stable" and set(r["positives"])-blocked})
                    for p in ROOT.glob("batch*/pairs.json"))
        costs.append(time.time()-start)
        status(stage="P1_scored",positive_sources=count,blocked=sorted(blocked),batch_seconds=costs)
        if count >= 12 or len(blocked)>=5:
            break
    status(stage="P1_complete")
    archive()
    if count < 12 or len(blocked)>=5:
        return finish("P1_insufficient_repeat_rescues_or_no_safe_action")
    limit = min(END,time.time()+4*3600)
    status(stage="P2_P3")
    archive()
    from . import learn, review
    result = learn.run(ROOT,check,lambda path:review.screen(ROOT,path,DEV,check))
    write_json(ROOT/"learning.json",result)
    status(updates=result.get("updates"),learning=result["status"])
    if not result["eligible"]:
        return finish("P2_gate_failed")
    cleanup()
    limit = min(END,time.time()+9000)
    status(stage="P4")
    outcome = review.confirm(ROOT,result,DEV,HOLDS,check)
    finish(outcome)


if __name__=="__main__":
    (ROOT/"started.lock").open("x").close()
    try:
        main()
    except TimeoutError as exc:
        finish(str(exc))
    except BaseException as exc:
        traceback.print_exc()
        status(stage="failed",error=repr(exc))
        raise
