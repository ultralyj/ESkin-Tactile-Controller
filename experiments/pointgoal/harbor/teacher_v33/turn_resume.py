"""3.3.6-D3. Resume untouched turn snapshots using the acquisition actor width.

The failed stage, pre-action arrays and original tolerance are immutable. No
outcomes have been sampled when this recovery starts. Padding is exclusively
for a forward pass, never for physics, scoring or fitting.
"""
from contextlib import contextmanager
import gc
from pathlib import Path
import shutil
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from harbor.pointgoal.core import sha
from harbor.pointgoal_v3.bank import Snapshot
from . import brake, fast_pool as pool, panel, turn
from .evidence import read, save
from .learn import load
from .night import Run


PARENT = "more04"
JOB = "resume04"
FILES = ("ground.json","ground.npz","state.pt","turns.pt","protocol.json","lift.json","lift.pt")
VERSION = "3.3.6-D3"


def parent(root):
    folder = root/PARENT
    state = read(root/(PARENT+"-end.json"))
    protocol = read(folder/"protocol.json")
    if (state["stage"]!="failed" or state["job"]!=PARENT or "1 / 1760" not in state["error"]
            or "(13, 29)" not in state["error"] or state["supervised_updates"] or state["ppo_updates"]
            or state["seed"]!=pool.JOBS[PARENT][0] or state["lanes"]!=55
            or protocol["job"]!=PARENT or protocol["hashes"]!=pool.hashes()
            or protocol["seed"]!=state["seed"] or protocol["role"]!="train"
            or set(k.name for k in folder.iterdir())!=set(FILES)):
        raise ValueError("An untouched failed preflight is required")
    audit = read(root/"lift-audits"/(PARENT+".json"))
    frozen = {name:sha(folder/name) for name in FILES}
    if any(frozen[k]!=v for k,v in audit["hashes"].items()):
        raise ValueError("Original physical state or demonstration changed")
    return dict(version=VERSION,code=sha(Path(__file__)),parent=PARENT,resumed_by=JOB,
                end=sha(root/(PARENT+"-end.json")),initial_seconds=state["finished"]-state["start"],
                original=frozen,atol=panel.TOL,width=panel.N)


def infer_at_width(forward,obs,ids,width):
    n = len(ids)
    if not 0<n<=width:
        raise ValueError("Invalid inference width")
    index = torch.arange(width,device=ids.device)%n
    batched = {k:v.index_select(0,index) for k,v in obs.items()} if isinstance(obs,dict) else obs[index]
    return forward(batched)[:n]


class Aligned(brake.Braked):
    def features(self,obs):
        if hasattr(self,"aligned_once") or len(self.env.ids)==panel.N:
            return super().features(obs)
        self.aligned_once = True
        n = len(self.env.ids)
        previous = self.history
        super().features(obs)
        self.native_turn = turn.observation(self,obs).clone()
        self.history = previous
        forward = self.actor.forward
        def aligned(observation):
            return infer_at_width(forward,observation,self.env.ids,panel.N)
        with patch.object(self.actor,"forward",aligned):
            out = super().features(obs)
        self.nominal = self.nominal[:n]
        self.fixed_turn = turn.observation(self,obs).clone()
        if self.base.shape!=(n,14) or self.nominal.shape!=(n,14):
            raise ValueError("Extra inference slots reached the controller")
        return out


@contextmanager
def alignment(dest):
    records = []
    check = pool.restored
    def measured(c,obs,window,g,idx):
        expected = g.x[idx]
        raw = (c.native_turn-expected).abs()
        fixed = (c.fixed_turn-expected).abs()
        values = []
        for i,k in (raw>panel.TOL).nonzero().tolist():
            values.append(dict(source=int(g.src[idx[i]]),row=i,feature=turn.NAMES[k],
                               before=float(raw[i,k]),after=float(fixed[i,k])))
        records.append(dict(n=len(idx),raw_max=float(raw.max()),aligned_max=float(fixed.max()),
                            outside_before=values,outside_after=int((fixed>panel.TOL).sum())))
        save(dest/"alignment.json",records)
        if not torch.isfinite(fixed).all() or not torch.isfinite(raw).all():
            raise ValueError("Non-finite input after restoration")
        return check(c,obs,window,g,idx)
    with patch.object(brake,"Braked",Aligned),patch.object(pool,"restored",measured):
        yield


def restore(root,dest):
    proof = parent(root)
    save(dest/"resume.json",proof)
    for name,digest in proof["original"].items():
        shutil.copyfile(root/PARENT/name,dest/name)
        if sha(dest/name)!=digest:
            raise ValueError("Changed copy")
    meta = read(dest/"protocol.json")
    seed = meta["seed"]
    a,b = load(dest/"state.pt"),load(dest/"turns.pt")
    cuda = lambda rows:{k:v.cuda() for k,v in rows.items()}
    static = cuda(a["static"])
    x = b["x"].cuda()
    if (len(x)!=55 or tuple(b["names"])!=turn.NAMES or not brake.permitted(x).all()
            or not torch.equal(a["source"],b["source"]) or not torch.equal(a["age"],b["age"])):
        raise ValueError("Missing or changed triggers")
    with np.load(dest/"ground.npz") as z:
        if (int(z["steps"].max())!=panel.H or not np.array_equal(z["source"],np.arange(panel.N))
                or z["branch_frame"].any() or not (z["task"]=="Air").all()):
            raise ValueError("Unexpected ground layout")
        prefix = {k:z[k] for k in z.files if k not in static and k not in ("steps","source","branch_frame","task")}
        for k,v in static.items():
            np.testing.assert_array_equal(z[k],v.cpu().numpy())
    src,age = a["source"].cuda(),a["age"].cuda()
    if not prefix["ready"][a["age"].numpy(),a["source"].numpy()].all():
        raise ValueError("No matching turn in the original ground pass")
    return proof,meta,SimpleNamespace(seed=seed,prefix=prefix,base=read(dest/"ground.json"),
                    cost=panel.N*panel.H,opportunities=int(prefix["ready"].any(0).sum()),
                    noise=panel.clouds(static["size"],seed+1),static=static,src=src,age=age,
                    snap=Snapshot(cuda(a["snapshot"])),history=a["history"].cuda(),
                    features=a["features"].cuda(),x=x)


@torch.inference_mode()
def resume(run):
    if run.name!=JOB:
        raise ValueError("Wrong recovery job")
    run.status(stage="validating_original")
    pool.check_earlier(run.root,PARENT)
    pool.authorized(run.root,"gate04")
    dest = run.root/JOB
    dest.mkdir()
    run.archive(pool.FILES+["turn_resume.py"])
    captured,spec,g = restore(run.root,dest)
    run.check()
    with alignment(dest):
        verify = pool.verify_start(run,dest,g)
        del g.noise
        gc.collect()
        torch.cuda.empty_cache()
        report = dict(**spec,restore=verify,opportunities=g.opportunities,candidates=len(g.src),
                      original_clean=sum(r["clean_carry"] for r in g.base),passed=None,ppo_updates=0,
                      supervised_updates=0,steps=g.cost+verify["simulated_steps"],new_tips=[],
                      positive=[],resume=captured)
        def finish(reason):
            evidence = {f.name:sha(f) for f in dest.iterdir() if f.is_file() and
                        f.suffix in (".pt",".json",".npz") and f.name!="result.json"}
            seconds = time.time()-run.state["start"]+captured["initial_seconds"]
            report.update(seconds=seconds,rate_per_hour=3600*len(report["positive"])/seconds,evidence=evidence)
            save(dest/"result.json",report)
            return reason
        def phase(ids,reps,seed,name):
            rows,steps,mismatch = pool.roll(run,dest,g,ids,reps,seed,name)
            report["steps"] += steps
            report[name] = dict(n=len(rows),draws=reps,commands_max=mismatch,
                     wins=sum(y["win"] for r in rows for y in r["trials"]),
                     actual=sum(y["actual"] for r in rows for y in r["trials"]),
                     harmed=sorted({r["source"] for r in rows if any(pool.risk(t) for t in r["trials"])}))
            report["new_tips"] = pool.new_tips(rows)
            return rows
        pre = phase(list(range(len(g.src))),2,spec["stream"],"screen")
        if report["new_tips"]:
            return finish("turn_new_tip")
        rows = phase(pool.sources(pre,g.base,False),8,spec["stream"]+100,"stress")
        if report["new_tips"]:
            return finish("turn_new_tip")
        report["positive"] = [r["index"] for r in rows if pool.good_train(r,g.base)]
        report["perfect"] = [r["index"] for r in rows if r["index"] in report["positive"] and pool.confirmed(r,8)]
        return finish("turn_sources_checked")


if __name__=="__main__":
    Run(sys.argv[1],JOB,2400).execute(resume)
