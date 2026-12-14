"""3.5.10. Training uses cached train-only ground approaches. All acceptance uses ground starts."""
import time
from pathlib import Path
import torch
from harbor.pointgoal_v3.bank import Bank, Snapshot
from harbor.teacher22.edge_control import Control
from harbor.teacher_v33 import panel
from tacdex.cartesian import protect_chassis
from .bank import ROOT
from .policy import context, control, forces, run_heads


def load_bank(seed, device):
    state = torch.load(ROOT/f"dock-{seed}.pt",map_location=device,weights_only=True)
    return Snapshot(state["data"])


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def metrics(data, stage, style):
    a = data["armor_impulse_Ns"]
    arm = a[:,:,:2]+a[:,:,2:4]
    contact = (arm[:,:,:,0]>2e-5).all(-1)
    high = data["height_m"]>.05
    support = contact & high & (arm[:,:,:,1]>0).all(-1)
    ready = data["fresh"]
    pressure = data["forearm_N"]
    dual = (pressure>0).all(-1)
    any_pad = (pressure>0).any(-1)
    t = torch.arange(1,len(a)+1,device=a.device)[:,None]
    live = t<=data["steps"]
    lift = high.cummax(0).values
    interval = ready & live & lift
    positive = interval & dual & support
    def count(x):
        return (live & x).sum(0)
    def any_tick(x):
        return (live & x).any(0)
    def frac(x):
        return count(x)/data["steps"].clamp_min(1)
    denominator = count(interval)
    num = count(positive)
    coverage = num/denominator.clamp_min(1)
    exposure = ready & live & (t>55)
    features = count(exposure & dual)/count(exposure).clamp_min(1)
    touched = any_tick(contact)
    lifted = any_tick(support)
    idx = torch.arange(len(lifted),device=a.device)
    end = data["steps"]-1
    error = data["error_m"]
    delta = (error[:-1]-error[1:])*(support[:-1]&support[1:]&live[1:])
    progress = (delta.sum(0)/error[0].clamp_min(.1)).clamp(-1,1)
    final = t>data["steps"]-25
    slow = (data["speeds"]<a.new_tensor([.03,.1,.03,.1])).all(2)
    quiet = count(support & slow & final)/25
    tail = count(final & support)==25
    last = count(final & support & slow & (error<.02))==25
    history = torch.cummax(t*contact,0).values
    regrasp = (live[1:] & contact[1:] & (history[:-1]>0) & (t[1:]-history[:-1]>5)).any(0)
    ground = (live[1:] & (a[1:,:,8,0]>0) & lift[:-1]).any(0)
    wrist = any_tick(data["wrist_end_N"]>0)
    hit = any_tick(data["chassis_hit_50hz"])
    drop = any_tick(data["dropped"])
    tip = any_tick(data["tipped"])
    risk = wrist | hit | drop | tip | regrasp | ground
    held = tail & ~risk
    # The curriculum is scored separately. No dock-start sample can pass the final gate.
    physical = (num/24).clamp_max(1)
    stable = count(support & slow)
    long = (count(support)/65).clamp_max(1)
    cost = 1.4*wrist + 2*hit + 3*tip + 1.3*(drop|ground) + .6*regrasp
    skin = (2*physical+1.5*features+.5*frac(ready & any_pad)*2.5
            +2*coverage*(denominator/20).clamp_max(1))
    if style=="contact":
        skin = skin*2.3 + 1.5*features + .7*any_tick(ready&dual)
    if style=="steady":
        skin = skin*.6
    if style in ("loaded_pad","pad_motion","transition","sustained","carry","settle","transport"):
        # Only new bilateral readouts while actually lifting count. Reward
        # sustained use more than a brush. No reward for idle ground pressure.
        last_pad = count(positive & final)
        duration = (denominator/20).clamp_max(1)
        skin = (6*physical + 4*coverage*duration + .5*num.clamp_max(6)
                + 3*held*(last_pad/10).clamp_max(1))
    clean = (~risk).float()
    reward = .2*touched + .4*lifted + long + (1.3*held + skin)*(.25+.75*clean) - cost
    if stage>=2:
        reward += 2*quiet*clean + 1.4*held + 1.2*(stable/50).clamp_max(1)*clean
    if stage>=3:
        reward += 4*progress*clean + 2*held + 1.5*any_tick(error<.02)*clean
    if stage>=4:
        reward += (5*last + 3*count(final & slow & support & (error<.02))/25)*clean
    if style=="pad_motion":
        reward += held*(coverage>=.8)*(3+progress)*2 + .5*count(positive & final)
    if style=="transition":
        # Short initial contacts get little credit without subsequent holding.
        unilateral = count(interval & any_pad & support)/denominator.clamp_min(1)
        reward += (held*(.7+2*unilateral+4*num.clamp_max(10).float().sqrt())
                   + 2*quiet*clean + 4*(coverage>=.8)*held)
    if style=="sustained":
        # Consecutive fresh bilateral readings, ignoring intervening stale frames.
        prev = torch.cummax(t*interval,0).values[:-1]
        pair = positive[1:] & (prev>0) & positive[(prev-1).clamp_min(0),idx]
        runs = pair.sum(0).clamp_max(8)
        reward += held*(1.5*quiet + 5*num.clamp_max(3).float().sqrt()
                        + 2*runs + 10*coverage*duration + last_pad.clamp_max(8))
    if style in ("carry","settle","transport"):
        # Reward only supported progress. Reject gains made after release.
        close = ((.12-error[end,idx])/.1).clamp(0,1)
        reward += clean*(3*progress + 3*held*close + 4*held*coverage)
        if style=="transport":
            moving = (data["speeds"][:,:,0]>.03) | (data["speeds"][:,:,1]>.1)
            paired = count(positive & moving)
            travel = (progress/.45).clamp(0,1)
            # Credit moving contact only with supported progress and retention.
            reward += held*travel*(4+paired.clamp_max(10)*.8) - 2*(drop|ground)
        if style=="settle":
            reward += clean*(4*quiet*close + 8*last + 3*(coverage>=.8)*last)
            # A single excessive velocity breaks the full 25-tick criterion.
            # Give partial credit for reducing the worst excursion near goal.
            window = final & live
            box_rate = data["speeds"][:,:,2:]/a.new_tensor([.03,.1])
            worst_rate = (box_rate.amax(2)*window).amax(0)
            worst_error = (error*window).amax(0)
            precision = ((.08-worst_error)/.06).clamp(0,1)
            reward += held*precision*(2+6/(1+(worst_rate-1).clamp_min(0)))
    return dict(reward=reward, loaded=lifted, held=held, static=held & (quiet==1),
                dual=any_tick(positive), both=count(positive), samples=denominator, skin=coverage,
                held_and_pad=held & any_tick(positive), paired_tail=held & (count(positive & final)>=8),
                peak_pressure=pressure.amax((0,2)),moving_samples=count(interval & (data["speeds"][:,:,0]>.03)),
                moving_both=count(positive & (data["speeds"][:,:,0]>.03)),
                skin80=held & (coverage>=.8) & (denominator>=10), contact=any_tick(ready&dual),
                drop=drop,wrist=wrist,chassis=hit,tip=tip,ground=ground,regrasp=regrasp,
                progress=progress, near=any_tick(error<.02), quiet=quiet, tail=last & ~risk)


def describe(m, index=slice(None)):
    result = {}
    for key,val in m.items():
        batch = val[index]
        result[key] = round(float(batch.mean()),6) if batch.is_floating_point() else int(batch.sum())
    result["n"] = len(m["held"][index])
    result["pooled_skin"] = round(result["both"]/max(1,result["samples"]),6)
    return result


@torch.inference_mode()
def roll(env, actor, obs, horizon, stage, params, deadline, *, heads=None, static=None, ablate=False):
    # Whole episodes use signal timing identical to the training cut at a multiple of ten.
    ground = static is not None
    ids, p = env.ids,env.p
    first = torch.full_like(ids,horizon)
    end = (1000-env.episode_length_buf).clamp_max(horizon)
    age = torch.full_like(ids,-1 if ground else 0)
    stamp = p.skin.read().stamp_s.clone()
    err = env._error(ids)[0]
    out = {}
    if ground:
        params = {s:err.new_zeros((len(ids),net.log_std.numel())) for s,net,_ in heads}
    for t in range(horizon):
        if t%20==0 and time.time()>=deadline:
            raise TimeoutError("budget reached")
        if ground and t%10==0 and heads:
            armed = (age<0) & (obs["context"][:,0]>0) & (t<end)
            fresh_heads = run_heads(heads,context(env,obs))
            params = {k:torch.where(armed[:,None],v,params[k]) for k,v in fresh_heads.items()}
            age = torch.where(armed,0,age)
        action = control(actor,obs,age,params,forces(env),stage,err,ablate)
        expected = protect_chassis(action.clamp(-1,1),obs["grasp_adjust"])
        obs,_,_,extra = env.step(action)
        m = extra["metrics"]
        err = m["error_m"]
        first = torch.where((err<.02) & (first==horizon) & (t<end),t+1,first)
        if ground or stage==4:
            end = torch.minimum(end,first+75)
        end = torch.where(m["tipped"] & (t<end),t+1,end)
        age += (age>=0).long()
        skin = p.skin.read()
        bad = p.history_t.bool() | ~((m["applied_action"]-expected).abs()<=1e-6).all(1)
        bad |= ~torch.isfinite(p.q).all(1)
        frame = dict(error_m=err,height_m=m["height_m"],armor_impulse_Ns=p.armor.tensor,
                     chassis_hit_50hz=m["chassis_hit"].bool(),wrist_end_N=m["wrist_end_N"],
                     dropped=m["dropped"],tipped=m["tipped"],bad=bad,
                     speeds=torch.stack([v.norm(dim=1) for v in
                                 (p.v[:,:2],p.v[:,3:6],p.v[:,-6:-3],p.v[:,-3:])],1),
                     fresh=skin.ready & (skin.stamp_s>stamp),forearm_N=forces(env))
        if ground:
            frame.update(qpos=p.q,ctrl=p.ctrl,applied_action_50hz=m["applied_action"],
                         box_pose_50hz=torch.cat((p.pos[:,p.box],p.rot[:,p.box].flatten(1)),1),
                         changed=(age>0))
        stamp = skin.stamp_s.clone()
        for k,v in frame.items():
            if t==0:
                out[k] = v.new_empty((horizon,*v.shape))
            out[k][t].copy_(v)
    out.update(steps=end,first_end=torch.minimum(first,end))
    if ground:
        out.update(static)
    valid = torch.arange(horizon,device=ids.device)[:,None]<end
    check(not (valid & out["bad"]).any(),"overflow, nonfinite trajectory or chassis protection mismatch")
    check(all(torch.isfinite(v).all() for v in out.values()),"nonfinite records")
    return out
