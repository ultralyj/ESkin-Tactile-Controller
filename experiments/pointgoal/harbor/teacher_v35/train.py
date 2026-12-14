"""3.5.10. Train and checkpoint a Teacher residual head with existing edge_ppo.Learner."""
import argparse
from datetime import datetime
import hashlib
import json
import time
import shutil
from pathlib import Path

import torch

from .bank import ROOT, read, save_json, save_pt, panel, Bank, Control
from .sim import check, roll, metrics, load_bank, describe
from .policy import context, Trainer, gesture, policy, run_heads, ppo


def signature(net):
    return ppo.digest(net.state_dict().values())


def run(args):
    name = args.name
    root = ROOT/name
    root.mkdir(exist_ok=False)
    cfg = read(ROOT/(name+".json"))
    cfg["version"] = "3.5.10"
    # The settle preset adds bounded arm smoothing and angular trim.
    # Retain the four-output control as the separate carry comparison.
    if (cfg["stage"]==4 and cfg["style"]=="settle" and
            len(cfg["scale"])==4 and not cfg.get("init")):
        cfg["offset"] += [.58,-.18]
        cfg["scale"] += [.34,.46]
        cfg["settle_controls"] = ["distance_m","damping","grip_m","xy_trim",
                                  "arm_smoothing","rotation_trim"]
    files = [ROOT/p for p in cfg.get("parents",[])]
    files.append(ROOT/"dock-451102.pt")
    if cfg.get("init"):
        files.append(ROOT/cfg["init"])
    files += [Path(__file__).parent/f for f in ("bank.py","train.py","sim.py","policy.py")]
    files += [Path("harbor/teacher22/edge_ppo.py"),Path("harbor/runs/teacher22-loaded01/303-F.pt")]
    cfg["sources"] = {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    save_json(root/"setup.json",cfg)
    stage = cfg["stage"]
    horizon = cfg["horizon"]
    n = cfg.get("n",512)
    deadline = min(read(ROOT/"start.json")["end"] - 90, cfg.get("until",float("inf")))
    env, actor = panel._model(n,cfg["seed"])
    learner = Trainer(env.device,cfg["seed"],stage,cfg["sigma"],cfg["lr"],len(cfg["scale"]))
    if cfg.get("init"):
        old = torch.load(ROOT/cfg["init"],weights_only=True,map_location=env.device)
        check(old["stage"]==stage,"wrong head")
        learner.policy.mean.load_state_dict({k[5:]:v for k,v in old["weights"].items() if k.startswith("mean.")})
    bank = Bank(env, Control(env,actor,"F"))
    data = [load_bank(seed,env.device) for seed in cfg["banks"]]
    dev = load_bank(451102,env.device)
    heads = [policy(ROOT/f,env.device) for f in cfg.get("parents",[])]
    check(all(k<stage for k,_,_ in heads),"duplicate head")
    print("Ready",name,stage,n,signature(learner.policy),flush=True)
    signature0 = signature(learner.policy)
    stats = {}
    def loop(k, valid):
        nonlocal stats
        start = time.monotonic()
        seed = 452000 if valid else cfg["seed"]+k*97
        env.rng.manual_seed(seed)
        src = dev if valid else data[k%len(data)]
        with torch.inference_mode():
            index = env.ids % len(src) if valid else torch.randint(len(src),(n,),device=env.device,generator=learner.rng)
            obs = bank.restore(src,env.ids,index)
            check(torch.equal(env.episode_length_buf,src.data["env.episode_length_buf"][index]),"clock restore")
            x = context(env,obs)
            mean = learner.policy(x)
            raw = mean if valid else mean+torch.randn(mean.shape,device=env.device,generator=learner.rng)*learner.policy.log_std.exp()
            lp = ppo.log_prob(raw,mean,learner.policy.log_std)
            params = run_heads(heads,x)
            if not valid or k>=0:
                params[stage] = gesture(raw,stage,cfg)
            out = roll(env,actor,obs,horizon,stage,params,deadline)
            result = metrics(out,stage,cfg["style"])
            desc = describe(result)
            z = params.get(stage,mean)
            zmean = z.mean(0).tolist()
            elite = z[result["reward"].topk(max(n//10,1)).indices].mean(0).tolist()
        path = root/(("val" if valid else "step")+f"{k:04d}")
        if not valid:
            stats = learner.learn(x.clone(),raw.clone(),lp.clone(),result["reward"].clone())
            check(stats["grad"]>0 and stats["replay_error"]<=1e-4,"no update or bad likelihood")
            check(signature(learner.policy)!=signature0,"actor unchanged")
            save_pt(path.with_suffix(".pt"),dict(version=cfg["version"],stage=stage,setup=cfg,iteration=k,
                    weights=learner.policy.state_dict(),state=learner.state(),actor_sha=signature(learner.policy)))
        save_pt(path.with_suffix(".rows.pt"),dict(source=index.cpu(),x=x.cpu(),raw=raw.cpu(),
                command=z.cpu(),scores={key:v.cpu() for key,v in result.items()}))
        record = dict(version=cfg["version"],name=name,stage=stage,iteration=k,validation=valid,metrics=desc,
                      opt=stats,parameters=zmean,elite=elite,seed=seed,signature=signature(learner.policy),
                      start=signature0,seconds=round(time.monotonic()-start,2),
                      time=datetime.now().astimezone().isoformat())
        save_json(path.with_suffix(".json"),record)
        save_json(root/"latest.json",record)
        print(path.name,round(record["seconds"],2),{m:desc[m] for m in
              ("reward","contact","dual","held","skin80","pooled_skin","static","drop","wrist","near","tail")},flush=True)
        if not (root/"finish").exists():
            rest = min(12.,record["seconds"]*cfg.get("rest_fraction",.09))
            time.sleep(max(0.,min(rest,deadline-time.time())))
    reason="planned"
    k=0
    try:
        if not cfg.get("skip_baseline"):
            loop(-1,True)
        loop(0,True)
        for i in range(1,cfg["steps"]+1):
            if time.time()>=deadline or (root/"finish").exists() or shutil.disk_usage(root).free<8*2**30:
                reason="budget or operator"
                break
            loop(i,False)
            k=i
            if i%cfg["period"]==0 or i==cfg["steps"] or (root/"finish").exists():
                loop(i,True)
    except TimeoutError:
        reason="deadline"
    save_json(root/"finished.json",dict(reason=reason,updates=k,stats=stats,
              changed=signature(learner.policy)!=signature0,time=datetime.now().astimezone().isoformat()))
    print("Finished",k,reason,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    run(parser.parse_args())
