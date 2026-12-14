"""Freeze restricted action and source labels before launching a new validation pool."""
from pathlib import Path
import sys
import time

from harbor.pointgoal.core import sha
from .evidence import read, save, MIN_TRAIN
from .motion_gate import manifest, VALIDATION_STREAMS
from .pool import ROLES


def freeze(root, name, pool, jobs, noise):
    seed, role = ROLES[pool]
    if role != "verification" or pool == "motion01" or (root/pool).exists() or (root/name).exists():
        raise ValueError("A new unobserved scene pool is required")
    disabled = {3, 4, 5}
    blocked = disabled | {k for job in jobs for k in read(root/job/"summary.json")["blocked"]}
    rows = [r for job in jobs for r in manifest(root, job, blocked, False)]
    keys = {(r["seed"], r["source"]) for r in rows}
    count = sum(bool(r["action"]) for r in rows)
    if count < MIN_TRAIN or len(keys) != len(rows) or any(k[0] == seed for k in keys):
        raise ValueError("Invalid, overlapping, or insufficient training labels")
    dest = root/("declared-"+name)
    dest.mkdir()
    save(dest/"training.json", rows)
    offset = (int(pool[-2:])-1)*100
    plan = dict(version="3.3.2-R1", time=time.time(), source=pool, seed=seed,
                jobs=jobs, positive=count, test="sealed", priority=[2, 1],
                noise=int(noise), streams=[s+offset for s in VALIDATION_STREAMS],
                excluded=sorted(disabled), train_sha=sha(dest/"training.json"),
                hold_sha=sha(Path(__file__).with_name("hold.py")), updates=0)
    save(dest/"plan.json", plan)
    print(plan, flush=True)


if __name__ == "__main__":
    root, name, pool, jobs, noise = sys.argv[1:]
    freeze(Path(root), name, pool, jobs.split(","), noise)
