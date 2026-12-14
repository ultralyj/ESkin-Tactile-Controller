"""3.3.0. Launch one audited simulation stage. No gradients in the probe process."""
import gc
import os
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import torch

from harbor.pointgoal.core import read, write_json, sha

DEADLINE = 1797210000  # 2026-12-14 09:00 China
VERSION = "3.3.0"


class Run:
    def __init__(self, root, name, seconds):
        self.root = Path(root)
        self.name = name
        self.root.mkdir(exist_ok=True, parents=True)
        (self.root/(name+".lock")).open("x").close()
        start = time.time()
        self.state = dict(version=VERSION, pid=os.getpid(), start=start, deadline=DEADLINE,
                          limit=min(DEADLINE, start+seconds), job=name, stage="setup",
                          teacher="303-F", test="sealed", supervised_updates=0, ppo_updates=0)
        self.last = 0
        self.status()

    def status(self, **kw):
        self.last = time.time()
        self.state.update(kw, heartbeat=self.last, local=datetime.now().isoformat(timespec="seconds"))
        write_json(self.root/"status.json", self.state)
        print(self.state, flush=True)

    def check(self):
        if time.time() >= self.state["limit"] or (self.root/"STOP").exists():
            raise TimeoutError("deadline or local stop")
        if time.time() - self.last > 18:
            if shutil.disk_usage(self.root).free < 12*1024**3:
                raise RuntimeError("Less than 12 GiB free")
            # Let the laptop cool between chunks without changing device settings.
            stats = subprocess.run(["nvidia-smi", "-i", "0", "--query-gpu=temperature.gpu",
                                    "--format=csv,noheader,nounits"], timeout=8, check=True,
                                   capture_output=True, text=True)
            temp = int(stats.stdout.strip())
            delay = 18 if temp >= 88 else 10 if temp >= 86 else 5 if temp >= 84 else 2 if temp >= 82 else 0
            self.status(temperature_c=temp, rest_s=delay)
            if temp >= 91:
                raise TimeoutError("Local thermal pause")
            if delay:
                time.sleep(min(delay, max(0, self.state["limit"]-time.time())))
                self.check()

    def archive(self, files):
        folder = self.root/"source"/self.name
        folder.mkdir(parents=True)
        hashes = {}
        for file in files:
            path = Path(__file__).with_name(file)
            shutil.copyfile(path, folder/file)
            hashes[file] = sha(folder/file)
        write_json(folder/"hashes.json", hashes)

    def execute(self, fn, *args):
        try:
            self.check()
            result = fn(self, *args)
            self.status(stage="finished", result=result, finished=time.time())
        except TimeoutError as exc:
            self.status(stage="stopped", error=str(exc), finished=time.time())
        except BaseException as exc:
            self.status(stage="failed", error=repr(exc), finished=time.time())
            traceback.print_exc()
            raise
        finally:
            write_json(self.root/(self.name+"-end.json"), self.state)


def probe(run, seed):
    from . import panel
    run.archive(["night.py","policy.py","panel.py"])
    root = run.root
    dest = root/run.name
    mask = root/"blocked.json"
    if not mask.exists():
        write_json(mask, [])
    if any(read(p)["seed"] == seed for p in root.glob("*/spec.json")):
        raise RuntimeError("Duplicate pool seed")
    run.status(stage="P1_collect", seed=seed, device=torch.cuda.get_device_name(), n=panel.N)
    collected = panel.collect(dest, seed, run.check)
    gc.collect()
    torch.cuda.empty_cache()
    run.status(stage="P1_search", groups=collected["groups"], verified=collected["passed"])
    result = panel.search(dest, run.check)
    write_json(mask, result["blocked"])
    run.status(positive_sources=result["n_positive"], blocked=result["blocked"])
    return "probe_complete"


def resume_search(run, pool):
    """Keep verified F states. A search that lacked a complete pair is kept separate."""
    from . import panel
    root = run.root
    dest = root/pool
    spec, report = read(dest/"spec.json"), read(dest/"collected.json")
    if (spec["policy"]!=sha(Path(__file__).with_name("policy.py"))
            or spec["module"]!=sha(Path(panel.__file__))
            or report["passed"]!=len(read(dest/"states.json"))
            or report["seed"]!=spec["seed"] or (dest/"search").exists()):
        raise RuntimeError("Invalid resumption")
    run.archive(["night.py","policy.py","panel.py"])
    run.status(stage="P1_search", seed=spec["seed"], device=torch.cuda.get_device_name(), n=panel.N,
               groups=report["groups"], verified=report["passed"])
    result = panel.search(dest,run.check)
    write_json(root/"blocked.json",result["blocked"])
    run.status(positive_sources=result["n_positive"],blocked=result["blocked"])
    return "probe_complete"


if __name__ == "__main__":
    root, name, seed = sys.argv[1:]
    if name=="resume" and seed=="batch00":
        Run(root,name,4200).execute(resume_search, seed)
    elif name not in {"batch00", "batch01", "batch02", "batch03", "action_check"}:
        raise ValueError("Choose a training pool or the independent action check")
    else:
        Run(root, name, 4400).execute(probe, int(seed))
