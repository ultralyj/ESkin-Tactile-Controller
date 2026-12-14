"""3.4.2. Paired terminal intervention in simulation from first-hit states.

The source rollout is the unchanged night experiment. This module runs only
in a separate process after the scheduled search and cannot promote a policy.
"""
import time
from unittest.mock import patch

import numpy as np
import torch

from harbor.pointgoal_v3.bank import Bank, Snapshot
from tacdex.model import action_targets
from . import experiment
from .experiment import Control32, panel, protect_chassis, wheel_commands, decelerate

VERSION = "3.4.2"
EXTRA = ("history", "left", "choice", "used", "streak", "loss", "ended", "released")
FIELDS = ("qpos", "ctrl", "applied_action_50hz", "box_pose_50hz", "error_m", "height_m",
          "armor_impulse_Ns", "chassis_hit_50hz", "wrist_end_N", "dropped", "tipped",
          "speeds", "fresh", "forearm_N", "changed")
NAMES = ("F","stop","hold","both")
ORDER = (0,1,2,3,3,2,1,0)


def check(flag, label):
    if not flag:
        raise RuntimeError(label)


class ArrivalBank(Bank):
    def _live(self):
        live = super()._live()
        live.update(("arrival."+key, getattr(self.control,key)) for key in EXTRA)
        return live


@torch.inference_mode()
def capture(env, actor, seed, folder, deadline):
    captures = []
    seen = torch.zeros_like(env.ids,dtype=torch.bool)

    class Observer(Control32):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.bank = ArrivalBank(env,self)

        def after(self,actual,done):
            active_before = ~self.ended
            result = super().after(actual,done)
            # A terminated lane still advances in the vectorized simulation.
            # Preserve a hit on the final transition, ignore all padding.
            ids = env.ids[active_before & env.reached & ~seen]
            if len(ids):
                captures.append((ids.clone(),self.bank.save(ids)))
                seen[ids] = True
            return result

    with patch.object(experiment,"Control32",Observer):
        rows = experiment.rollout(env,actor,seed,0.,0,folder/"floor",deadline)
    with np.load(folder/"floor.npz") as archive:
        data = dict(archive)
    hit = [r["case"] for r in rows if r["first"]]
    check(hit == torch.nonzero(seen).flatten().tolist(), "hit capture mismatch")
    if not captures:
        return rows,data,[],None
    source = torch.cat([i for i,_ in captures])
    snap = Snapshot.cat([s for _,s in captures])
    ids = source.tolist()
    check(np.array_equal(snap.data["env.episode_length_buf"].cpu().numpy(),
                         data["first_end"][ids]), "late capture")
    check(np.array_equal(snap.data["p.q"].cpu().numpy(),
                         data["qpos"][data["first_end"][ids]-1,ids]), "hit pose")
    supported = snap.data["obs.supported"].flatten().tolist()
    for i,loaded in zip(ids,supported,strict=True):
        rows[i]["supported_at_hit"] = bool(loaded)
    chosen = [i for i in hit if rows[i]["clean"] and rows[i]["supported_at_hit"]
              and data["first_end"][i] < 1000]
    if not chosen:
        return rows,data,[],None
    index = torch.tensor([ids.index(i) for i in chosen],device=env.device,dtype=torch.long)
    saved = snap.select(index)
    with (folder/"arrival.pt").open("xb") as file:
        torch.save(dict(source=chosen,seed=seed,version=VERSION,
                        snapshot={k:t.cpu() for k,t in saved.data.items()}),file)
    return rows,data,chosen,saved


def restore(env, c, snapshot, index):
    bank = ArrivalBank(env,c)
    obs = bank.restore(snapshot,env.ids,index)
    live = bank._live()
    same = torch.stack([torch.eq(live[k],v.index_select(0,index)).all()
                        for k,v in snapshot.data.items()])
    if not same.all():
        bad = [k for k,ok in zip(snapshot.data,same.tolist()) if not ok]
        raise RuntimeError(f"restoration mismatch {bad}")
    return obs


def command(c, obs, park, mode):
    c.features(obs)
    env = c.env
    cmd = c.act(obs, torch.zeros_like(c.left))
    # Use the actual current servo target at the hit, not its joint pose.
    holding = (mode & 2) != 0
    stopping = (mode & 1) != 0
    offset = park - env.ready
    lo, hi = env.p.limits.unbind(1)
    frozen = (offset/torch.where(offset>=0,hi-env.ready,env.ready-lo)).clamp(-1.,1.)
    arms = torch.where(holding[:,None],frozen,cmd[:,:12])
    adjust = obs["grasp_adjust"]
    request = decelerate(obs["proprio"][:,-2:])
    guarded = protect_chassis(torch.cat((arms,request),1),adjust)
    wheels = torch.where(stopping[:,None],guarded[:,12:],cmd[:,12:])
    c.arm_gate |= holding
    c.drive_gate |= stopping
    action = torch.cat((arms,wheels),1)
    c.expected = protect_chassis(action.clamp(-1,1),adjust)
    c.wheels = wheel_commands(env,action,adjust)
    # Counterfactual terminal setpoints after ten 2 ms servo substeps.
    prior = env.p.ctrl[:,2:].clone()
    f_arm = action_targets(c.reference,env.ready,env.p.limits)[0]
    limit = env.p.rates*.02
    reference = prior+(f_arm-prior).clamp(-limit,limit)
    return action, torch.cat((c.f_wheels,reference),1)


@torch.inference_mode()
def simulate(env,actor,source,snapshot,noise,direct,indices,modes,deadline):
    p = env.p
    lanes = len(indices)
    check(0<lanes<=len(env.ids), "invalid lane count")
    pad = len(env.ids)-lanes
    index = env.ids.new_tensor(list(indices)+[indices[0]]*pad)
    mode = env.ids.new_tensor(list(modes)+[0]*pad)
    src = env.ids.new_tensor(source)[index]
    c = Control32(env,actor)
    obs = restore(env,c,snapshot,index)
    age = env.episode_length_buf.clone()
    check(obs["supported"].all() and env.reached.all(), "unloaded arrival")
    park = p.ctrl[:,2:].clone()
    length = (1000-age).clamp_max(75)
    stamp = p.skin.read().stamp_s.clone()
    duration = int(length.max())
    failed = torch.zeros_like(age,dtype=torch.bool)
    out = {}

    def sample(*args,**kwargs):
        return noise[env.episode_length_buf.clamp_max(1000),src]

    with patch("tacdex.env.sample_surface",sample):
        for t in range(duration):
            if t%10==0 and time.monotonic()>=deadline:
                raise TimeoutError
            active = (t < length) & ~failed
            cmd,reference_ctrl = command(c,obs,park,mode)
            obs,_,_,info = env.step(cmd)
            m = info["metrics"]
            failed |= m["tipped"]
            guard,delta = c.after(m["applied_action"],failed | (t+1==length))
            diff = (p.ctrl-reference_ctrl).abs()
            drift = (p.ctrl[:,2:]-park).abs().amax(1)
            arm_err = diff[:,2:].amax(1)
            wheel_err = diff[:,:2].amax(1)
            bad = (p.history_t.bool() | ~(guard<=1e-6)
                   | (((mode&1)==0) & ~(wheel_err<=2e-6))
                   | (((mode&2)==0) & ~(arm_err<=1e-5))
                   | (((mode&2)!=0) & ~(drift<=1e-5)))
            if (active & bad).any():
                raise RuntimeError(f"step {t} actuator or physics audit {env.ids[active&bad].tolist()}")
            skin = p.skin.read()
            speeds = torch.stack([v.norm(dim=1) for v in
                                  (p.v[:,:2],p.v[:,3:6],p.v[:,-6:-3],p.v[:,-3:])],1)
            frame = dict(qpos=p.q,ctrl=p.ctrl,applied_action_50hz=m["applied_action"],
                         box_pose_50hz=torch.cat((p.pos[:,p.box],p.rot[:,p.box].flatten(1)),1),
                         error_m=m["error_m"],height_m=m["height_m"],armor_impulse_Ns=p.armor.tensor,
                         chassis_hit_50hz=m["chassis_hit"].bool(), wrist_end_N=m["wrist_end_N"],
                         dropped=m["dropped"],tipped=m["tipped"],speeds=speeds,
                         fresh=skin.ready & (skin.stamp_s>stamp),
                         forearm_N=skin.force_N.reshape(len(env.ids),2,21,16)[:,:,14:].sum((2,3)),
                         changed=delta>1e-6,reference_ctrl=reference_ctrl,reference_action=c.reference,
                         effective=(wheel_err>1e-5)|(arm_err>1e-5),valid=active)
            stamp = skin.stamp_s.clone()
            for k,v in frame.items():
                if not t:
                    out[k] = v.new_empty((duration,lanes,*v.shape[1:]))
                out[k][t].copy_(v[:lanes])
    trace = {k:v.cpu().numpy() for k,v in out.items()}
    check(all(np.isfinite(v[trace["valid"]]).all() for v in trace.values()),"nonfinite branch")
    src = src[:lanes].cpu().numpy()
    at = age[:lanes].cpu().numpy()
    check(np.array_equal(direct["first_end"][src],at),"branch age")
    original = direct["applied_action_50hz"][at,src]
    err = np.max(np.abs(trace["reference_action"][0]-original),axis=1)
    check(np.all(err<=1e-6),f"changed initial F action {err.max()}")
    actual = np.max(np.abs(trace["applied_action_50hz"][0]-original),axis=1)
    check(np.all(actual[np.asarray(modes)==0]<=1e-6),"initial F action")
    trace.update(source=src,at=at,mode=np.asarray(modes),command_error=err)
    return trace


def splice(direct,trace):
    idx,at = trace["source"],trace["at"]
    selected = {k:(v[:,idx].copy() if k in FIELDS else v[idx].copy())
                for k,v in direct.items()}
    for j,begin in enumerate(at):
        length = int(trace["valid"][:,j].sum())
        end = begin+length
        check(0<length<=75 and end<=1000,"invalid suffix")
        check(trace["valid"][:length,j].all(),"discontinuous suffix")
        for k in FIELDS:
            selected[k][begin:end,j] = trace[k][:length,j]
            selected[k][end:,j] = selected[k][end-1,j]
        selected["steps"][j] = end
    return selected
