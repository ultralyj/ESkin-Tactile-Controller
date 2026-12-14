"""v3.5.2. Static-hold control diagnostics, interleaved matched docked starts."""
import argparse
from unittest.mock import patch

import torch
from . import sim
from .bank import ROOT, read, panel, Bank, Control, save_json, save_pt
from .policy import policy, run_heads, context, control


@torch.inference_mode()
def run(name):
    root = ROOT/name
    root.mkdir(exist_ok=False)
    cfg = read(ROOT/(name+".json"))
    models = cfg["arms"]
    width = len(models)
    env,actor = panel._model(512,cfg["seed"])
    p = env.p
    fb = env.feedback
    bank = Bank(env,Control(env,actor,"F"))
    src = sim.load_bank(451102,env.device)
    # Selection by random seed, independent of outcomes. One identical scene per row group.
    assert 512%width==0
    count = 512//width
    chosen = torch.randperm(len(src),device=env.device)[:count]
    keys = chosen.repeat_interleave(width)
    obs = bank.restore(src,env.ids,keys)
    env.rng.manual_seed(cfg["seed"]+1)
    x = context(env,obs)
    params = {}
    for i,trial in enumerate(models):
        idx = slice(i,None,width)
        entries = run_heads([policy(ROOT/f,env.device) for f in trial["heads"]],x[idx])
        for s,value in trial.get("fixed",{}).items():
            entries[int(s)] = x.new_tensor(value).expand(count,-1)
        for key,v in entries.items():
            if key not in params:
                params[key] = torch.zeros((512,v.size(-1)),device=env.device)
            params[key][idx] = v
    for s in (3,4):
        if s in params:
            raise ValueError("probe is for static grasp only")
    # Every trial sees the same cloud sequence for the same static scene.
    size = env.size[::width]
    noise = panel.clouds(size,cfg["seed"]+2)
    ids = env.ids//width
    def paired(*a,**kw):
        return noise[env.episode_length_buf.clamp_max(1000),ids]
    link = [p.host.body(side+"_link4").id for side in ("l","r")]
    def measure():
        rotation = p.rot[:,link]
        xyz = p.pos[:,link] + (rotation@fb.forearm_local[...,None]).squeeze(-1)
        span = xyz[:,1]-xyz[:,0]
        axes = p.rot[:,p.box]
        normals = (span[:,None]@axes).squeeze(1)
        which = normals.abs().argmax(1)
        n = axes[env.ids,:,which]*normals[env.ids,which,None].sign()
        direction = torch.stack((n,-n),1)
        local = (rotation.transpose(2,3)@direction[...,None]).squeeze(-1)
        relative = xyz[:,:,2]-p.pos[:,p.box,2:3]
        return torch.cat((local.reshape(512,-1),relative),1)
    poses,angles = [],[]
    def observe(*a):
        poses.append(p.q.clone())
        angles.append(measure())
        return control(*a)
    with patch("tacdex.env.sample_surface",paired),patch.object(sim,"control",observe):
        out = sim.roll(env,actor,obs,cfg["horizon"],2,params,read(ROOT/"start.json")["end"]-30)
    poses = torch.stack(poses[1:]+[p.q.clone()])
    geometry = torch.stack(angles[1:]+[measure()])
    check = sim.metrics(out,2,"loaded_pad")
    summary = []
    active = (torch.arange(len(geometry),device=env.device)[:,None]<out["steps"])
    a = out["armor_impulse_Ns"]
    arms = a[:,:,:2]+a[:,:,2:4]
    loaded = (arms[:,:,:,0]>2e-5).all(-1)&(arms[:,:,:,1]>0).all(-1)&(out["height_m"]>.05)
    fresh = out["fresh"] & active
    pressure = (out["forearm_N"]>0).all(2)
    for i,trial in enumerate(models):
        idx = slice(i,None,width)
        row = dict(name=trial["name"],**sim.describe(check,idx))
        for key,mask in (("loaded",loaded),("active_pad",loaded&pressure),("pre_pad",~loaded&pressure)):
            select = (fresh&mask)[:,idx]
            samples = geometry[:,idx][select]
            row["geom_"+key] = dict(samples=len(samples),median=samples.median(0).values.tolist() if len(samples) else [])
        summary.append(row)
        print(trial["name"],row["held"],row["static"],row["held_and_pad"],row["both"],row["samples"],row["drop"],flush=True)
    save_pt(root/"probe.pt",dict(q=poses.cpu(),geometry=geometry.cpu(),size=env.size.cpu(),keys=keys.cpu(),
            actions={k:v.cpu() for k,v in params.items()},data={k:v.cpu() for k,v in out.items()}))
    save_json(root/"probe.json",dict(version="3.5.2",trials=summary,configuration=cfg))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    run(parser.parse_args().name)
