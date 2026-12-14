"""Run a pre-registered pool, paired probes, then stress the repeated rescues. No learning."""
import gc
import sys
import torch
from . import pool,pilot,stress
from .night import Run
from .evidence import read
from .capacity import reserve


def tidy(run, expected):
    if run.state.get("result")!=expected:
        raise SystemExit("Preceding stage did not complete")
    gc.collect()
    torch.cuda.empty_cache()


if __name__=="__main__":
    root,job,source,group,version,stream=sys.argv[1:]
    if source!="batch00" and source not in pool.ROLES:
        raise ValueError("Unregistered pool")
    from pathlib import Path
    if not (Path(root)/source/"collected.json").exists():
        run=Run(root,source,2500)
        with reserve():
            run.execute(pool.collect)
        tidy(run,"collected")
    group=None if group=="all" else "rest" if group=="rest" else int(group)
    run=Run(root,job,4200)
    with reserve():
        run.execute(pilot.pilot,source,group,version)
    tidy(run,"pilot_finished")
    if read(run.root/job/"summary.json")["positive"]:
        run=Run(root,job+"_stress",3600)
        with reserve():
            run.execute(stress.stress,source,job,int(stream))
