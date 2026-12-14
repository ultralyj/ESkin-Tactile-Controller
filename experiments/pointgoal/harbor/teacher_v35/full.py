"""v3.5.5. Same 1000-tick ground-start task and independent v3.4.1 audit."""
import argparse
from datetime import datetime
from unittest.mock import patch
import time

import numpy as np
import torch
from tacdex.cartesian import protect_chassis
from harbor.teacher_v34 import experiment, audit_night
from . import sim
from .bank import ROOT, read, save_json, panel
from .policy import policy, control


def exposure(data,i):
    n = int(data["steps"][i])
    a = data["armor_impulse_Ns"][:n,i]
    arms = a[:,:2]+a[:,2:4]
    high = data["height_m"][:n,i]>.05
    active = np.maximum.accumulate(high) & data["fresh"][:n,i]
    support = (arms[:,:,0]>2e-5).all(1) & (arms[:,:,1]>0).all(1) & high
    both = (data["forearm_N"][:n,i]>0).all(1)
    dual = active & support & both
    total = int(active.sum())
    count = int(dual.sum())
    fraction = count/max(total,1)
    used = data["feedback_effect"][:n,i]
    # Commands at tick t can only use observations up to t-1.
    prior = np.r_[False,np.maximum.accumulate(high)[:-1]]
    return dict(samples=total,both=count,skin=fraction,skin80=bool(fraction>=.8),
                after_lift_ticks=int(prior.sum()),after_lift_actions=int((prior&used).sum()),
                sustained80=bool(total>=10 and fraction>=.8),
                acted=bool(used.any()),sensed_actions=int(used.sum()),
                loaded=bool(support.any()),any_bilateral=bool(dual.any()))


@torch.inference_mode()
def evaluate(env,actor,root,seed,heads,mode,deadline):
    dest = root/f"{seed}-{mode}"
    if dest.with_suffix(".npz").exists() or dest.with_suffix(".json").exists():
        raise FileExistsError(dest)
    rng = torch.Generator(device=env.device).manual_seed(seed)
    cases = panel._sample_cases(torch.ones_like(env.ids),"box",rng,"train")
    noise = panel.clouds(cases[0],seed+1)
    static = panel._start(env,seed,cases)
    changed, acted = [], []
    use = heads if mode not in ("F","again") else []
    use_skin = any(s==2 for s,_,_ in use)
    def observe(actor,obs,age,params,force,stage,err,ablate):
        action = control(actor,obs,age,params,force,stage,err,ablate)
        def applied(cmd):
            return protect_chassis(cmd.clamp(-1,1),obs["grasp_adjust"])
        def diff(x,y):
            return (x-y).abs().amax(1)>1e-6
        actual = applied(action)
        ref = applied(actor(obs)) if use else actual
        changed.append(diff(actual,ref))
        if use_skin and not ablate:
            alt = applied(control(actor,obs,age,params,force,stage,err,True))
            acted.append(diff(actual,alt))
        else:
            acted.append(torch.zeros_like(env.ids,dtype=torch.bool))
        return action
    t0 = time.monotonic()
    with patch("tacdex.env.sample_surface",lambda *a,**k:noise[env.episode_length_buf,env.ids]), patch.object(sim,"control",observe):
        obs = env.get_observations()
        out = sim.roll(env,actor,obs,1000,4,{},deadline,static=static,heads=use,ablate=mode=="zero")
    out["changed"] = torch.stack(changed)
    out["feedback_effect"] = torch.stack(acted)
    data = {k:v.cpu().numpy() for k,v in out.items()}
    rows = experiment.score(data)
    for i,r in enumerate(rows):
        sensor = exposure(data,i)
        r.update(sensor)
        r["joint"] = r["settled"] and sensor["skin80"]
        r["joint_feedback"] = r["joint"] and sensor["after_lift_actions"]>0
    keys = ("first","clean","settled","chassis","wrist","tipped","dropped","landed","regrasp",
            "loaded","any_bilateral","both","samples","skin80","sustained80","acted","joint","joint_feedback")
    totals = {k:sum(r[k] for r in rows) for k in keys}
    totals.update(n=len(rows),skin_mean=sum(r["skin"] for r in rows)/len(rows),
                  coverage=totals["both"]/max(1,totals["samples"]))
    doc = dict(seed=seed,mode=mode,version="3.5.5",rows=rows,totals=totals,
               seconds=time.monotonic()-t0,split="train",time=datetime.now().astimezone().isoformat())
    with dest.with_suffix(".npz").open("xb") as f:
        np.savez(f,**data)
    path = dest.with_suffix(".json")
    save_json(path,doc)
    # For the historical verifier only, arm is a flag for allowed post-dock changes.
    checked = audit_night.verify_batch(path,dict(doc,brake_m=0.,arm=int(bool(use))))
    sim.check(all(r["dual"]==r["both"] for r in rows),"different bilateral counts")
    save_json(root/(dest.name+"-audit.json"),checked)
    print(seed, mode, round(doc["seconds"],1),totals,flush=True)
    return checked["static"]


def run(name):
    root = ROOT/name
    root.mkdir(exist_ok=name=="final")
    cfg = read(ROOT/(name+".json"))
    weights = [ROOT/p for p in cfg["heads"]]
    cfg["sha256"] = {str(p):audit_night.digest(p) for p in weights}
    if (root/"setup.json").exists() and read(root/"setup.json")!=cfg:
        raise ValueError("different weights or settings on restart")
    save_json(root/"setup.json",cfg)
    env,actor = panel._model(128,cfg["seeds"][0])
    heads = [policy(p,env.device) for p in weights]
    deadline = read(ROOT/"start.json")["end"]-15
    done = read(root/"complete.json")["completed"] if (root/"complete.json").exists() else []
    estimate = 400
    for seed in cfg["seeds"]:
        if seed in done:
            continue
        # Interrupted, unpaired measurements stay on disk for review.
        # Do not silently include partial prior pools or overwrite their files.
        if any(root.glob(f"{seed}-*")):
            continue
        if time.time() >= deadline-estimate or (root/"finish").exists():
            break
        start = time.time()
        scenes = set()
        for mode in cfg["modes"]:
            try:
                scenes.add(evaluate(env,actor,root,seed,heads,mode,deadline))
            except TimeoutError:
                save_json(root/"partial.json",dict(completed=done,seed=seed,mode=mode))
                break
        else:
            sim.check(len(scenes)==1,"mismatched static scenes")
            done.append(seed)
            save_json(root/"complete.json",dict(completed=done,config=cfg))
            estimate = (time.time()-start)*1.05
            continue
        break
    save_json(root/"finished.json",dict(seeds=done,time=datetime.now().astimezone().isoformat()))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    run(parser.parse_args().name)
