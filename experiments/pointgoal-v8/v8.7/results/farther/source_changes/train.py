"""Local Teacher 8.8. One joint PPO update per round. No remote logging."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
import shutil
import time
import numpy as np
import torch
import torch.nn.functional as F
from plant import KINDS, create_plants, ROOT
from teacher import Teacher, observe, record, score, compatible_weights, OBS, EXTENDED
from explore import correlate, history_terms, conditional

VERSION='8.8'
HERE=Path(__file__).resolve().parent


def fingerprint(net):
    return hash_weights(net.state_dict())


def hash_weights(weights):
    return hashlib.sha256(b''.join(x.detach().cpu().numpy().tobytes()
                                   for x in weights.values())).hexdigest()


def build_teacher(config,checkpoint,enable):
    old_dim=checkpoint['model']['actor.0.weight'].shape[1] if checkpoint else OBS
    dim=EXTENDED if enable else old_dim
    net=Teacher(dim).cuda()
    config.update(input_size=dim)
    if checkpoint:
        assert hash_weights(checkpoint['model'])==checkpoint['hash']
        expanded=compatible_weights(checkpoint['model'],dim)
        net.load_state_dict(expanded)
        assert fingerprint(net)==hash_weights(expanded)
        if dim!=old_dim:
            config.update(expanded_from=old_dim,expanded_hash=fingerprint(net))
    return net


@torch.no_grad()
def rollout(net,a,seed,config,*,noise=0.,mode='normal',trace=False):
    # Multiple reward variants share one simulation batch and one noise tensor.
    # Each variant still has exactly one policy across all three rigid bodies.
    multiple = isinstance(config,list)
    configs = config if multiple else [config]
    nets = net if multiple else [net]
    groups=len(configs)
    assert groups==len(nets) and a.n%groups==0
    n = a.n//groups
    config = configs[0]
    assert not multiple or (not trace and mode=='normal')
    assert all(c['n']==n and all(c[k]==config[k] for k in ('step','length','task','jitter','dr','distance'))
               for c in configs)
    length = config['length']
    assert length >= 50 and length%5 == 0
    a.reset(seed,mass_kg=config.get('mass_kg',.2),groups=groups,round_jitter=config.get('round_jitter'),
            turn_rad=config.get('turn_rad',.048),reach=config.get('reach',0.),shift_y=config.get('shift_y',0.),
            **{k:config[k] for k in ('jitter','dr','task','distance')})
    rng = torch.Generator(device=a.p.device).manual_seed(seed+900000)
    eps = torch.randn((length,n,12),generator=rng,device=a.p.device)
    rho=config.get('rho',0.)
    if noise and rho:
        eps=correlate(eps,rho)
    if multiple:
        for val in [a.q0,a.size,a.mass,a.goal_cloud,a.template,a.first_gap,a.p.rates]:
            for block in val.split(n)[1:]:
                assert torch.equal(val[:n],block)
        eps=eps.repeat(1,groups,1)
    rows, data = [], []
    extra_mask=None
    if nets[0].dim==EXTENDED:
        extra_mask=a.p.q.new_tensor([float(c.get('extra',False)) for c in configs])
        extra_mask=extra_mask.repeat_interleave(n)[:,None]
    delay=config.get('delay_steps',0)
    assert 0<=delay<=length-50 and (trace or not delay)
    for i in range(length):
        obs = observe(a,mode,hold_goal=i<delay,extra_mask=extra_mask)
        if multiple:
            mu,v = [torch.cat(y,0) for y in zip(*(m(x) for m,x in zip(nets,obs.split(n))))]
        else:
            mu,v = net(obs)
        u = mu+eps[i]*noise
        a.step(u,config['step'])
        data.append((obs,u,mu,v))
        row = record(a)
        if a.floor is not None:
            row['floor']=a.floor.tensor.clone()
        if trace:
            p = a.p
            row.update(q=p.q.clone(), target=p.targets.clone(), servo=p.ctrl.clone(),
                       taxels=a.forces.clone(), qvel=p.v.index_select(1,a.vidx),
                       impulse=p.armor.tensor.clone(),midpoint=a.midpoint)
        rows.append(row)
    a.check()
    d = {k:torch.stack([r[k] for r in rows]) for k in rows[0]}
    x,u,mu,v = [torch.stack(y) for y in zip(*data)]
    tail_obs=observe(a,mode,extra_mask=extra_mask) if not trace and any(c.get('bootstrap') for c in configs) else None
    if multiple:
        out=[]
        keys=('offset','R0','goal_R','turn_target','lift_m','initial_free','first_gap','size','mass',
              'template','servo_diff','action_diff','first_near')
        for j,(cfg,model) in enumerate(zip(configs,nets)):
            ix=slice(j*n,(j+1)*n)
            view=SimpleNamespace(kind=a.kind,n=n,pose_task=a.pose_task,**{k:getattr(a,k)[ix] for k in keys})
            obs_end=tail_obs[ix] if tail_obs is not None else None
            out.append(prepare(model,view,seed,cfg,False,{k:z[:,ix] for k,z in d.items()},
                               x[:,ix],u[:,ix],mu[:,ix],v[:,ix],obs_end))
        return out
    return prepare(net,a,seed,config,trace,d,x,u,mu,v,tail_obs)


def prepare(net,a,seed,config,trace,d,x,u,mu,v,tail_obs):
    n,length=a.n,config['length']
    r,alive,stats = score(d,a,config['goal_weight'],config.get('load_weight',0.),
                         config.get('surface_weight',0.),config.get('pressure_limit',0.),
                         config.get('path_weight',0.),config.get('traction_weight',0.),
                         config.get('depth_weight',0.),config.get('alignment_weight',0.),
                         config.get('rotation_weight',0.),config.get('setup_fraction',0.),
                         config.get('pivot_weight',0.))
    if not torch.isfinite(r).all() or not torch.isfinite(u).all():
        raise FloatingPointError('invalid rollout')
    assert (d['fresh'].sum(0)==length*2//5).all()
    summary = {k:int(z.sum()) if z.dtype==torch.bool else float(z.mean())
               for k,z in stats.items()}
    if 'turn_goal' in stats:
        summary['turn_error_mm']*=n/max(1,summary['turn_goal'])
        if 'pivot_neg' in stats:
            for side in ('pos','neg'):
                summary['pivot_'+side]*=n/max(1,summary['turn_'+side+'_goal'])
    if 'z_goal' in stats:
        if 'z_lever_sum' in summary:
            denominator=summary.pop('z_lever_count')
            summary['z_lever_mm']=summary.pop('z_lever_sum')/max(1e-12,denominator)
            summary['z_lever_frames']=int(round(denominator*n))
        for key in ('z_share','z_clear_mm','z_pressure','z_side_mm','z_velocity_mm_s','z_depth_mm',
                    'z_motion_fraction','z_motion_run','z_support_run','z_first_mm','z_last_mm'):
            if key in summary:
                summary[key] *= n/max(1,summary['z_goal'])
        for key,axis in [('x',0),('y',1)]:
            mask = a.offset[:,[j for j in range(3) if j!=axis]].norm(dim=1)<1e-5
            mask &= a.offset[:,axis].abs()>1e-5
            summary[key+'_goal'] = int(mask.sum())
            summary[key+'_success'] = int((mask&stats['success']).sum())
            summary[key+'_mm'] = float((mask*stats['err_mm']).sum())/max(1,int(mask.sum()))
    summary.update(n=n,seed=seed,servo_diff=float(a.servo_diff.max()),
                   action_diff=float(a.action_diff.max()))
    if trace:
        if config.get('delay_steps',0):
            d.update(delay_steps=a.ids.new_tensor(config['delay_steps']))
        if a.pose_task:
            d.update(target_rotation=a.goal_R,turn_target=a.turn_target)
        d.update(start_cloud=a.start_cloud,first_midpoint=a.first_midpoint,first_clearance=a.first_clearance,
                 first_near=a.first_near,policy_home=a.home,start_fraction=a.start_fraction)
        d.update(x=x,raw=u,mean=mu,initial=a.q0,template=a.template,start=a.start,
                 goal=a.goal,goal_cloud=a.goal_cloud,size=a.size,mass=a.mass,
                 yaw=a.yaw,initial_gap=a.first_gap,limits=a.p.limits,rate=a.p.rates,
                 **{'stat_'+k:z for k,z in stats.items()})
        return {k:z.cpu().numpy().copy() for k,z in d.items()},summary
    # Match the order of discounted returns when extending the credit horizon.
    # Do not scale the critic's own bootstrap value a second time.
    r=r*config.get('reward_scale',1.)
    if config.get('bootstrap',False):
        # Fixed length is only a sampling boundary. Never bootstrap collisions,
        # falls or other true failures, even on the very last decision.
        final_v = net.critic(tail_obs).squeeze(-1)
        r = bootstrap_timeout(r,stats['lost'],final_v,config['gamma'])
    return (x,u,mu,v,r,alive),summary


def bootstrap_timeout(rewards,terminal,final_v,gamma):
    out = rewards.clone()
    out[-1] += gamma*torch.where(terminal,0.,final_v)
    return out


def gae(v,r,alive,gamma,lam):
    adv = torch.empty_like(r)
    future = carry = torch.zeros_like(v[0])
    for i in range(len(r)-1,-1,-1):
        carry = (r[i]-v[i]+gamma*(future+lam*carry))*alive[i]
        future = v[i]*alive[i]
        adv[i] = carry
    return adv


def update(net,ao,vo,batches,sigma,hp):
    assert tuple(batches)==KINDS
    assert all(len(z)==6 and z[0].shape[:2]==(hp['length'],hp['n']) for z in batches.values())
    x,u,old,v,r,alive = [torch.cat(z,1) for z in zip(*batches.values())]
    adv = gae(v,r,alive,hp['gamma'],hp['lam'])
    targets = v+adv
    energy = (adv-adv[alive].mean()).square()*alive
    tail_fraction = energy[-10:].sum()/energy.sum().clamp_min(1e-12)
    ids = alive.flatten().nonzero().flatten()
    rho=hp.get('rho',0.)
    if rho:
        px,pu,a,sd,prev=history_terms(x,u,ids,rho,sigma)
        last_old=old.flatten(0,1)[prev]
    x,u,old,adv,targets = [z.flatten(0,1)[ids] for z in (x,u,old,adv,targets)]
    adv = (adv-adv.mean())/adv.std().clamp_min(1e-6)
    if rho:
        old=conditional(old,last_old,pu,a)
    else:
        sd=torch.full_like(old[:,:1],sigma)
    logbase = -.5*((u-old)/sd).square().sum(1)
    history=[]
    stopped = False
    asteps = 0
    for epoch in range(hp['epochs']):
        for ix in torch.randperm(len(x),device=x.device).split(hp['batch']):
            if len(ix)<64:
                continue
            mu,val = net(x[ix])
            if rho:
                mu=conditional(mu,net.actor(px[ix]),pu[ix],a[ix])
            ratio = (-.5*((u[ix]-mu)/sd[ix]).square().sum(1)-logbase[ix]).exp()
            obj = -torch.minimum(ratio*adv[ix],ratio.clamp(.8,1.2)*adv[ix]).mean()
            loss = F.mse_loss(val,targets[ix])
            ao.zero_grad(set_to_none=True)
            vo.zero_grad(set_to_none=True)
            (loss+obj).backward()
            torch.nn.utils.clip_grad_norm_(net.actor.parameters(),.5,error_if_nonfinite=True)
            torch.nn.utils.clip_grad_norm_(net.critic.parameters(),2.,error_if_nonfinite=True)
            if not stopped:
                ao.step()
                asteps+=1
            vo.step()
            with torch.no_grad():
                kl = .5*((old[ix]-mu)/sd[ix]).square().sum(1).mean()
                history.append(torch.stack((obj.detach(),loss.detach(),kl,((ratio-1).abs()>.2).float().mean())))
        with torch.no_grad():
            new=net.actor(x)
            if rho:
                new=conditional(new,net.actor(px),pu,a)
            kl = .5*((old-new)/sd).square().sum(1).mean().item()
            if kl > hp['max_kl']:
                stopped=True
    if kl>hp['max_kl']*1.15:
        ao.param_groups[0]['lr'] = max(5e-6,ao.param_groups[0]['lr']*.75)
    elif kl<hp['max_kl']*.45:
        ao.param_groups[0]['lr'] = min(hp['lr'],ao.param_groups[0]['lr']*1.15)
    out = dict(zip(('actor','value_loss','mean_kl','clip'),torch.stack(history).mean(0).tolist()))
    out.update(kl=kl,lr=ao.param_groups[0]['lr'],actor_steps=asteps,critic_steps=len(history),
               last10_fraction=float(tail_fraction),
               samples=len(x),sources=alive.sum((0,)).view(3,-1).sum(1).tolist())
    return out


def write(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8')


def snapshot(out):
    target=out/'source'
    target.mkdir()
    for pattern in ('*.py','profiles*.json','report.html','check_report.cjs'):
        for file in HERE.glob(pattern):
            shutil.copy2(file,target/file.name)


def save(root,name,obj):
    tmp=root/(name+'.tmp')
    torch.save(obj,tmp)
    os.replace(tmp,root/(name+'.pt'))


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('out',type=Path)
    cli.add_argument('--init',type=Path)
    cli.add_argument('--task',default='contact')
    cli.add_argument('--round_jitter',type=float)
    cli.add_argument('--extra',action=argparse.BooleanOptionalAction,default=None)
    cli.add_argument('--rho',type=float,default=0.)
    cli.add_argument('--surface_weight',type=float,default=0.)
    cli.add_argument('--pressure_limit',type=float,default=0.)
    cli.add_argument('--path_weight',type=float,default=0.)
    cli.add_argument('--traction_weight',type=float,default=0.)
    cli.add_argument('--depth_weight',type=float,default=0.)
    cli.add_argument('--alignment_weight',type=float,default=0.)
    cli.add_argument('--rotation_weight',type=float,default=0.)
    cli.add_argument('--setup_fraction',type=float,default=0.)
    cli.add_argument('--pivot_weight',type=float,default=0.)
    cli.add_argument('--turn_rad',type=float,default=.048)
    cli.add_argument('--reward_scale',type=float,default=1.)
    cli.add_argument('--bootstrap',action='store_true',help='Value bootstrap on valid timeouts only')
    cli.add_argument('--paired_resume',action='store_true',
                     help='Reuse V8.1 hyperparameters, optimizer state, noise schedule and seeds')
    for key,val in dict(seed=821000,n=128,rounds=80,length=120,batch=2048,epochs=4,every=8,
                        step=.006,sigma=.075,end_sigma=.035,goal_weight=.0,load_weight=0.,distance=.01,
                        jitter=1.,dr=.0,mass_kg=.2,lr=.00015,v_lr=.0015,max_kl=.025,gamma=.975,lam=.92,rest=0.).items():
        cli.add_argument('--'+key,default=val,type=type(val))
    args=cli.parse_args()
    version=VERSION
    round0=0
    horizon=args.rounds
    base=args.seed
    if args.paired_resume:
        if not args.init or not args.bootstrap:
            cli.error('Paired V8.1.1 continuation requires --init and --bootstrap')
        prev=torch.load(args.init,map_location='cpu',weights_only=True)
        version='8.1.1'
        args.rho=0.
        args.surface_weight=args.pressure_limit=args.path_weight=0.
        args.traction_weight=args.depth_weight=args.alignment_weight=args.rotation_weight=args.setup_fraction=0.
        args.pivot_weight=0.
        args.reward_scale=1.
        assert prev['version']=='8.1'
        parent=prev['config']
        round0=prev['iteration']
        horizon=parent['rounds']
        assert round0+args.rounds<=horizon and round0>0
        for k in vars(args):
            if k in parent and k not in ('init','rounds'):
                setattr(args,k,parent[k])
        base=parent['seed']
        args.seed=base+round0*3
        del prev
    if args.rounds < 1 or args.every < 1 or args.step<=0 or min(args.sigma,args.end_sigma,args.reward_scale)<=0:
        cli.error('Positive rounds, interval, step and exploration required')
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    config={k:v for k,v in vars(args).items() if k not in ('out','init')}
    config.update(version=version,kinds=KINDS,init=str(args.init.resolve()) if args.init else None,
                  shuffle_seed=base+300000+round0,schedule_start=round0,schedule_rounds=horizon)
    write(out/'config.json',config)
    snapshot(out)
    plants=create_plants(args.n,pressure=bool(args.pivot_weight))
    torch.manual_seed(args.seed)
    checkpoint=torch.load(args.init,weights_only=True,map_location='cuda:0') if args.init else None
    if args.extra is None:
        config['extra']=bool(checkpoint and checkpoint['config'].get('extra'))
    net=build_teacher(config,checkpoint,config['extra'])
    write(out/'config.json',config)
    ao=torch.optim.Adam(net.actor.parameters(),lr=args.lr)
    vo=torch.optim.Adam(net.critic.parameters(),lr=args.v_lr)
    total=0
    if args.init:
        total=checkpoint['total']
        config.update(parent_hash=checkpoint['hash'],parent_total=total,
                      parent_iteration=checkpoint['iteration'],optimizers='restart')
        if args.paired_resume:
            ao.load_state_dict(checkpoint['actor_opt'])
            vo.load_state_dict(checkpoint['critic_opt'])
            for opt,name in ((ao,'actor_opt'),(vo,'critic_opt')):
                for s in opt.state.values():
                    s['step']=s['step'].cpu()
                steps={int(s['step']) for s in opt.state.values()}
                assert len(steps)==1
                config[name+'_offset']=steps.pop()
            config['optimizers']='resume'
        write(out/'config.json',config)
    def checkpoint_at(k):
        return dict(version=version,iteration=k,total=total,model=net.state_dict(),
                    actor_opt=ao.state_dict(),critic_opt=vo.state_dict(),
                    hash=fingerprint(net),config=config)
    def log(label,k,results,**kwargs):
        info=dict(label=label,iteration=k,total=total,seconds=round(time.monotonic()-start,2),
                  results=results,**kwargs)
        with (out/'events.jsonl').open('a',encoding='utf8') as f:
            f.write(json.dumps(info,allow_nan=False)+'\n')
        print(label,k,info['seconds'],{kind:(z['touch'],z['stable'],z['rigid'],
              round(z['gap_mm'],2),round(z['err_mm'],2),round(z['force_N'],2),
              round(z['reward'],2)) for kind,z in results.items()},flush=True)
    start=time.monotonic()
    save(out,'initial',checkpoint_at(0))
    best=-math.inf
    for k in range(args.rounds+1):
        before=fingerprint(net)
        if k%args.every==0 or k==args.rounds:
            results={a.kind:rollout(net,a,809200+i,config)[1] for i,a in enumerate(plants)}
            assert fingerprint(net)==before
            log('dev',k,results,hash=before)
            quality=[(r['stable']+r['success'])/r['n']+.3*r['bilateral']
                     -.01*r['gap_mm']-.03*r['err_mm']-.03*r['cloud_mm']-.5*r['lost']/r['n']
                     -.04*max(r['peak_N']-(8 if args.load_weight else 4),0)
                     + (load_quality(r) if args.load_weight else 0.)
                     for r in results.values()]
            value=min(quality)+sum(quality)/3
            save(out,'round%04d'%k,checkpoint_at(k))
            if value>best:
                best=value
                save(out,'best',checkpoint_at(k))
                write(out/'best.json',dict(iteration=k,value=value,hash=before,results=results))
        if k==args.rounds:
            break
        batches,results={},{}
        sigma=args.sigma*(args.end_sigma/args.sigma)**((k+round0)/max(horizon-1,1))
        for i,a in enumerate(plants):
            batches[a.kind],results[a.kind]=rollout(net,a,args.seed+3*k+i,config,noise=sigma)
            assert fingerprint(net)==before
        torch.manual_seed(config['shuffle_seed']+k)
        stats=update(net,ao,vo,batches,sigma,config)
        total+=stats['actor_steps']
        save(out,'latest',checkpoint_at(k+1))
        log('train',k+1,results,update=stats,noise=sigma,before=before,after=fingerprint(net))
        if args.rest>0 and (k+1)%4==0 and k+1<args.rounds:
            time.sleep(args.rest)
    write(out/'finished.json',dict(total=total,rounds=args.rounds,hash=fingerprint(net)))


def load_quality(r):
    return ((.55*r['z_success']+.45*r['z_air'])/max(r['z_goal'],1)
            +.30*min(1.,max(-1.,r['z_share']))
            +.15*sum(r[k+'_success']/max(1,r[k+'_goal']) for k in ('x','y')))


if __name__=='__main__':
    main()
