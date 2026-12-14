"""3.4.2. Check terminal replay by mapping a recorded trajectory back onto itself."""
from pathlib import Path
import sys

import numpy as np

from .arrival import FIELDS, ORDER, splice
from .arrival_run import analyze
from .audit_night import read


def test(path):
    with np.load(path.with_suffix(".npz")) as z:
        direct = dict(z)
    original = read(path.with_suffix(".json"))["rows"]
    chosen = [r["case"] for r in original if r["clean"] and direct["first_end"][r["case"]]<1000]
    if not chosen:
        raise ValueError("No arrival to verify")
    src = np.repeat(chosen,len(ORDER))
    at = direct["first_end"][src]
    ticks = at[None,:]+np.arange(75)[:,None]
    trace = {k:direct[k][ticks.clip(max=999),src] for k in FIELDS}
    trace.update(source=src,at=at,mode=np.tile(ORDER,len(chosen)),valid=ticks<direct["steps"][src],
                 reference_ctrl=trace["ctrl"].copy(),
                 effective=np.zeros_like(ticks,dtype=bool), command_error=np.zeros_like(src))
    merged = splice(direct,trace)
    for j,i in enumerate(src):
        n = original[i]["end"]
        for k in FIELDS:
            np.testing.assert_array_equal(merged[k][:n,j],direct[k][:n,i])
    out = {}
    analyze(direct,original,trace,0,out)
    assert list(out)==chosen
    for i,item in out.items():
        assert len(item["variants"])==4
        for copies in item["variants"].values():
            assert len(copies)==2
            for r in copies:
                for k,v in original[i].items():
                    if k in ("reward","progress"):
                        np.testing.assert_allclose(v,r[k],rtol=1e-6,atol=1e-6)
                    else:
                        assert v==r[k], (k,v,r[k])
    print("Replay round trip",path.name,len(chosen),"arrivals",len(src),"lanes",flush=True)


if __name__=="__main__":
    for p in sys.argv[1:]:
        test(Path(p))
