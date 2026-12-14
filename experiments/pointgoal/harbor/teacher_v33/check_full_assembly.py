"""Reproduce the assembly-only failure in the first P4 attempt, without running physics."""
from pathlib import Path
import sys
import numpy as np
from harbor.pointgoal.core import sha
from . import panel, brake
from .evidence import read,save


def examine(root):
    path = root/"full01"
    dest = root/"full01-assembly.json"
    if (dest.exists() or read(root/"full01-end.json")["stage"]!="failed"
            or (path/"summary.json").exists() or (path/"examples.pt").exists()):
        raise ValueError("Expected only the failed initial full01 attempt")
    k = read(path/"chosen.json")
    with np.load(path/"original.npz") as a,np.load(path/"matched.npz") as b:
        src = b["source"][2::3]
        ticks = b["branch_frame"][2::3]
        if k!={"source":src.tolist(),"age":ticks.tolist()}:
            raise ValueError("Wrong mapping")
        audit,terminal,ctrl = a["audit"],a["done"],a["ctrl"]
        for x,y in ((audit,b["audit"]),(terminal,b["done"]),(ctrl,b["ctrl"])):
            for i,(j,t) in enumerate(zip(src,ticks,strict=True)):
                if not np.array_equal(x[:t,j],y[:t,3*i+2]):
                    raise ValueError("Changed prefix")
                x[t:,j]=y[t:,3*i+2]
    end = terminal.argmax(0)+1
    start = np.zeros_like(end)
    data = dict(audit=audit)
    if not terminal.any(0).all():
        raise ValueError("Missing terminal")
    try:
        panel._audit(data,start,end)
    except RuntimeError as error:
        if str(error)!="Intervention affected a protected or unauthorized channel":
            raise
        reason = str(error)
    else:
        raise ValueError("Expected the original error")
    proof = brake.proof(path/"matched.npz")
    counts = brake.audit(data,start,end)
    live,braking,expected = brake.braking_frames(audit,start,end)
    speed = live & ((np.abs(audit[...,6]-audit[...,8])>panel.TOL)
              |(np.abs(audit[...,2]-audit[...,0])>panel.TOL))
    if not np.array_equal(braking,expected) or (speed & ~braking).any() or not speed.any():
        raise ValueError("A speed change is not explained by the certified exit")
    samples = []
    for j in np.flatnonzero(braking.any(0)):
        loc = int(braking[:,j].argmax())
        drift = float(np.abs(ctrl[braking[:,j],j,2:]-ctrl[loc-1,j,2:]).max())
        ix, = np.flatnonzero(src==j)
        branch = proof[3*ix+2]
        if drift>1.e-5 or branch["first"]!=loc:
            raise ValueError("Servo changed or independent proof missing")
        samples.append(dict(source=int(j),brake=branch,speed_change_frames=int(speed[:,j].sum()),
                            actuator_drift_rad=drift))
    with brake.controller():
        if not np.array_equal(counts,panel._audit(data,start,end)):
            raise ValueError("Inconsistent registered controller check")
    save(dest,dict(version="3.3.6-P4.1",job="full01",test="sealed",role="failed_attempt_only",
         cause=reason,verified_speed_changes=int(speed.sum()),outside_brake=int((speed&~braking).sum()),
         braking=samples,hashes={name:sha(path/name) for name in ("original.npz","matched.npz","chosen.json")},
         code=sha(Path(__file__)),retained_training_episodes=0))
    print("Explained by pre-existing brake protocol",int(speed.sum()),samples)


if __name__=="__main__":
    examine(Path(sys.argv[1]))
