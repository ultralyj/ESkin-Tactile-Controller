"""3.3.4-D1. Independently score direct choices at a shared state, without search.

A common F prefix is valid until the first allowed intervention. Decisions for
all controllers are computed from that live sample and committed before scores
are read. Use the single alternative only for policies which selected it.
The separate, ordinary independent-lane policy test remains the promotion gate.
"""
import gc
from pathlib import Path
import sys

import numpy as np
import torch

from harbor.pointgoal.core import sha
from harbor.pointgoal.environment import _sample_cases
from harbor.pointgoal_v3.bank import Snapshot
from . import brake, panel
from .bounded_gate import authorized
from .bounded_rank import FILES, models
from .capacity import reserve
from .evidence import read, save, physical, HAZARDS
from .night import Run
from .turn import NAMES, Window


VERSION = "3.3.4-D1"
SOURCES = {"air01":4533101,"air02":4533201,"air03":4533301}
KEYS = ("region","opposite","first","second")
TURN = NAMES.index("turn_command")
SCALARS = ("success","clean_carry","dropped","grasp_lifted",*HAZARDS)


def decide(x,nets):
    if len(nets)!=2 or not torch.isfinite(x).all():
        raise ValueError("Invalid turn state or incomplete selector pair")
    allowed = brake.permitted(x)
    flags = [allowed, allowed & (x[:,TURN]<0)]
    for net in nets:
        scores = net.rank(x)
        chosen = scores[:,1]>=net.cut
        if (chosen & ~allowed).any() or not torch.isfinite(scores).all():
            raise ValueError("Attempted an unverified intervention")
        flags.append(chosen)
    return torch.stack(flags,1)


class Turns:
    """The shadow selector cannot inspect future scores or the episode label."""
    def __init__(self,env,nets):
        self.ids = env.ids
        self.nets = nets
        self.window = Window(self.ids)
        self.parts = []
        self.times = torch.full_like(self.ids,-1)

    def capture(self,t,bank,c,active,old):
        live = self.window.watch(c,c.env.get_observations()) & active
        c.ready_mask = live
        self.times.masked_fill_(live,t)
        seen = self.ids[live]
        if len(seen):
            x = self.window.x[seen]
            choices = decide(x,self.nets)
            keep = choices[:,0]
            ids = seen[keep]
            if len(ids):
                self.parts.append((ids,bank.save(ids),old[ids],c.history[ids],x[keep],choices[keep]))

    def finish(self):
        if not self.parts:
            raise ValueError("No in-range physical interventions in this panel")
        group = tuple(zip(*self.parts,strict=True))
        src = torch.cat(group[0])
        if len(src)!=len(src.unique()):
            raise ValueError("Duplicate source")
        age = self.times[src]
        if (age<0).any() or (age>=panel.H).any() or not torch.equal(self.window.at[src],age):
            raise ValueError("Mismatched intervention time")
        return (src,age,Snapshot.cat(group[1]),*(torch.cat(v) for v in group[2:]))


def manifest(src,age,choices):
    if (choices.shape!=(len(src),len(KEYS)) or len(age)!=len(src)
            or len(set(src))!=len(src) or not choices[:,0].all()):
        raise ValueError("Invalid precommitted decisions")
    return [dict(source=j,age=t,selected=dict(zip(KEYS,bits,strict=True)))
            for j,t,bits in zip(src,age,choices.tolist(),strict=True)]


def result(original,f,repeat,other,response,proof):
    controls = (original,f,repeat)
    if (len({r["source"] for r in (*controls,other)})!=1
            or any(r["changed"] or r["requested"] for r in controls)):
        raise ValueError("Mismatched originals or changed reference")
    active = bool(response["ok"] and other["arm_changed"] and other["changed"])
    added = [k for k in HAZARDS if other[k] and not original[k]]
    conservative = [k for k in HAZARDS if other[k] and not all(r[k] for r in controls)]
    disagreement = [k for k in SCALARS if len({r[k] for r in controls})>1]
    hit_loss = any(r["success"] for r in controls) and not other["success"]
    clean_loss = any(r["clean_carry"] for r in controls) and not other["clean_carry"]
    win = bool(active and other["clean_carry"] and not any(r["success"] for r in controls)
               and not proof and not conservative)
    return dict(source=original["source"],response=response,brake=proof,actual=active,
                original_loss=original["clean_carry"] and not other["clean_carry"],
                original_hit_loss=original["success"] and not other["success"],
                new_events=added,any_new_events=conservative,any_hit_loss=hit_loss,
                any_clean_loss=clean_loss,disagreement=disagreement,gain=win,
                direct_gain=other["clean_carry"] and not original["clean_carry"])


def summarize(originals,other,plan,proofs,tag):
    by_id = {r["source"]:j for j,r in enumerate(plan)}
    if (len(by_id)!=len(plan) or len(plan)!=len(proofs) or len(other)!=len(plan)
            or not set(by_id)<=set(range(len(originals))) or tag not in (*KEYS,"F")):
        raise ValueError("Incomplete direct decisions")
    out = list(originals)
    interventions = []
    for src,k in by_id.items():
        if src!=other[k]["source"] or src!=proofs[k]["source"] or src!=out[src]["source"]:
            raise ValueError("Incorrect outcome alignment")
        if tag!="F" and plan[k]["selected"][tag]:
            interventions.append(proofs[k])
            out[src]=other[k]
    keys = ("gain","direct_gain","original_loss","original_hit_loss","any_hit_loss","any_clean_loss",
            "new_events","any_new_events","actual","brake","disagreement")
    ids = {k:[a["source"] for a in interventions if a[k]] for k in keys}
    events = {k:[a["source"] for a in interventions if k in a["any_new_events"]] for k in HAZARDS}
    scores = {k:sum(bool(r[k]) for r in out) for k in SCALARS}
    return dict(total=len(out),selected=len(interventions),**scores,**ids,events=events,
                net=len(ids["gain"])-len(ids["any_clean_loss"]),
                clean_change=len(ids["direct_gain"])-len(ids["original_loss"]))


def previous(root, job, spec):
    """A finished process can be a negative verdict. Check all earlier panels."""
    for name in list(SOURCES)[:list(SOURCES).index(job)]:
        state = read(root/(name+"-end.json"))
        result_doc = read(root/name/"result.json")
        expected = {**spec,"dev_seed":SOURCES[name],"noise":SOURCES[name]+1,
                    "reset_seed":SOURCES[name]+2,"case_seed":SOURCES[name]}
        if (state.get("result") != "paired_forks_recorded" or state["stage"]!="finished"
                or result_doc["spec"]!=expected or result_doc["new_tips"]
                or result_doc["arms"]["region"]["events"]["tipped"]
                or result_doc["choices_sha"]!=sha(root/name/"choices.json")
                or result_doc["snapshot_sha"]!=sha(root/name/"state.pt")):
            raise ValueError("Previous panel was rejected, changed or incompatible")


@torch.inference_mode()
def run_panel(run,fit_job,check_job):
    root = run.root
    dest = root/run.name
    dest.mkdir()
    run.archive(FILES+["fork_air.py","bounded_check.py"])
    check = read(root/check_job/"result.json")
    fitted = root/fit_job
    nets,fit = models(fitted,"cuda")
    if (check["model_job"]!=fit_job or check["version"]!=brake.VERSION
            or read(root/(check_job+"-end.json")).get("stage")!="finished"):
        raise ValueError("A completed ordinary direct evaluation is required")
    authorized(root,fit["gate"])
    seed=SOURCES[run.name]
    if seed in fit["info"]["pools"] or any(read(p).get("seed")==seed for p in root.glob("*/spec.json")):
        raise ValueError("Development source overlap")
    spec = dict(version=VERSION,controller=brake.VERSION,fit=fit_job,check=check_job,
                weights=[v["sha"] for v in fit["results"].values()],
                protocol=sha(Path(__file__)),dev_seed=seed,noise=seed+1,n=panel.N,
                case_seed=seed,reset_seed=seed+2,task="Air",split="dev",
                surface="panel.clouds(static['size'], noise)[episode_length_buf, source]",
                role="diagnostic_only",test="sealed",arms=list(KEYS),original_pass=check["passed"])
    previous(root,run.name,spec)
    save(dest/"spec.json",spec)
    run.status(stage="shared_air_ground",seed=seed,lanes=panel.N)
    with reserve():
        env,actor = panel._model(panel.N,seed)
    rng = torch.Generator(device=env.device).manual_seed(seed)
    cases = _sample_cases(torch.ones_like(env.ids),"box",rng,"dev")
    noise = panel.clouds(cases[0],seed+1)
    static = panel._start(env,seed,cases)
    turns = Turns(env,nets)
    with brake.controller():
        prefix,prior_steps = panel._roll(env,actor,noise,run.check,collector=turns)
        src,age,snap,history,features,x,choices = turns.finish()
        if env.p.history_t.any() or not torch.equal(choices,decide(x,nets)):
            raise ValueError("Ground error or changed turn labels")
        plan = manifest(src.tolist(),age.tolist(),choices.cpu())
        save(dest/"choices.json",plan)
        panel._save(dest/"turns.pt",dict(x=x.cpu(),age=age.cpu(),source=src.cpu(),
                    choices=choices.cpu(),names=NAMES))
        panel._save(dest/"state.pt",dict(snapshot={k:v.cpu() for k,v in snap.data.items()},
                    history=history.cpu(),features=features.cpu(),age=age.cpu(),source=src.cpu(),
                    static={k:v.cpu() for k,v in static.items()},spec=spec))
        snapshot_sha = sha(dest/"state.pt")
        digest=sha(dest/"choices.json")
        originals = panel._score_save(dest/"ground",prefix,static,np.arange(panel.N),np.zeros(panel.N,int))
        if any(s["changed"] or s["requested"] for s in originals):
            raise ValueError("Shadow measurements altered F")
    seen = int((turns.times>=0).sum())
    del env,actor,turns
    gc.collect()
    torch.cuda.empty_cache()
    n=len(src)
    if 3*n>panel.N:
        raise ValueError("The diagnostic requires more than one suffix batch")
    run.status(stage="shared_air_fork",turns=seen,selected=n,lanes=3*n)
    with reserve():
        fork,actor = panel._model(3*n,seed)
    ids = fork.ids//3
    mapped = src[ids]
    start = age[ids]
    saved = (snap,history,features,ids,mapped,start)
    window = Window(fork.ids)
    call = torch.where(fork.ids%3==2,2,0)
    def act(c,obs,step):
        ready = window.watch(c,obs)
        c.ready_mask = ready
        if step==0:
            if not ready.all() or not torch.equal(window.at,start):
                raise ValueError("Cannot act on the restored turn")
            torch.testing.assert_close(window.x,x[ids],rtol=0,atol=panel.TOL)
            if not torch.equal(decide(window.x,nets),choices[ids]):
                raise ValueError("Changed current-state decision on restoration")
        elif ready.any():
            raise ValueError("Repeated intervention")
        return call
    with brake.controller():
        suffix,post_steps = panel._roll(fork,actor,noise,run.check,saved=saved,choose=act)
        if fork.p.history_t.any():
            raise ValueError("Constraint scratch exhausted")
        all_src,ages=mapped.cpu().numpy(),start.cpu().numpy()
        actual = suffix["applied_action_50hz"][0].reshape(n,3,14)
        reference = prefix["applied_action_50hz"][ages[::3],all_src[::3]]
        error=np.abs(actual[:,:2]-reference[:,None]).max(2)
        error_max=float(error.max())
        if not np.isfinite(error_max) or error_max>panel.TOL:
            raise ValueError(f"Restored F command differs by {error_max}")
        merged = panel.splice(prefix,suffix,all_src,ages)
        scores = panel._score_save(dest/"matched",merged,static,all_src,ages)
    path=dest/"matched.npz"
    brakes=brake.proof(path)
    steps = merged["done"].argmax(0)+1
    decisions = read(dest/"choices.json")
    if sha(dest/"choices.json")!=digest or decisions!=plan:
        raise ValueError("Decisions changed after collection")
    rows=[]
    for j,pick in enumerate(plan):
        f,y=3*j,3*j+2
        response=physical(merged["ctrl"],merged["qpos"],ages,steps,all_src,f,y,
                          fork.p.arm_q,merged["delta"])
        if brakes[f] or brakes[f+1]:
            raise ValueError("Unexpected brake in unmodified F")
        r = result(originals[pick["source"]],*scores[f:f+3],response,brakes[y])
        rows.append(r)
    save(dest/"evidence.json",rows)
    treatments = {k:summarize(originals,scores[2::3],plan,rows,k) for k in ("F",*KEYS)}
    result_doc = dict(spec=spec,choices_sha=digest,snapshot_sha=snapshot_sha,
                      pre_steps=prior_steps,post_steps=post_steps,
                      command_max=error_max,opportunities=seen,selected=n,arms=treatments,
                      new_tips=treatments["region"]["events"]["tipped"],ppo_updates=0,supervised_updates=0)
    save(dest/"result.json",result_doc)
    return "stop_new_tips" if result_doc["new_tips"] else "paired_forks_recorded"


if __name__ == "__main__":
    root,job,model,check = sys.argv[1:]
    Run(root,job,2100).execute(run_panel,model,check)
