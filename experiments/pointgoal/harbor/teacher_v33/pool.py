"""Generate a new 303-F bank for a prespecified role without training or screening."""
import sys
from . import panel
from .night import Run
from .evidence import read,save

# Distinct scene and surface seeds. All are drawn on the train distribution.
ROLES = {"additional01":(432303,"train"),"additional02":(433303,"train"),
         "additional03":(434303,"train"),"additional04":(435303,"train"),
         "motion01":(4473097,"verification"),"motion02":(4473197,"verification"),
         "motion03":(4473297,"verification"),"motion04":(4473397,"verification"),
         "motion05":(4473497,"verification"),"motion06":(4473597,"verification")}


def collect(run):
    seed,role=ROLES[run.name]
    root=run.root
    if any(read(p).get("seed")==seed for p in root.glob("*/spec.json")):
        raise ValueError("Seed reuse")
    run.archive(["pool.py","night.py","panel.py","policy.py","study.py","capacity.py"])
    run.status(stage="pool_collection",seed=seed,role=role,n=panel.N)
    dest=root/run.name
    dest.mkdir()
    save(dest/"role.json",dict(seed=seed,role=role,updates=0))
    report=panel.collect(dest,seed,run.check)
    run.status(verified=report["passed"],groups=report["groups"])
    return "collected"


if __name__=="__main__":
    root,name=sys.argv[1:]
    Run(root,name,2500).execute(collect)
