"""Local Teacher 8.1. One joint PPO update per round. No remote logging."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time
import numpy as np
import torch
import torch.nn.functional as F
from plant import KINDS, create_plants, ROOT
from teacher import Teacher, observe, record, score

VERSION='8.1'
HERE=Path(__file__).resolve().parent


def fingerprint(net):
    return hashlib.sha256(b''.join(x.detach().cpu().numpy().tobytes()
                                   for x in net.state_dict().values())).hexdigest()


@torch.no_grad()
def rollout(net,a,seed,config,*,noise=0.,mode='normal',trace=False):
    n = a.n
    length = config['length']
    assert length >= 50 and length%5 == 0
    a.reset(seed,**{k:config[k] for k in ('jitter','dr','task','distance')})
    rng = torch.Generator(device=a.p.device).manual_seed(seed+900000)
    eps = torch.randn((length,n,12),generator=rng,device=a.p.device)
    rows, data = [], []
    for i in range(length):
        obs = observe(a,mode)
        mu,v = net(obs)
        u = mu+eps[i]*noise
        a.step(u,config['step'])
        data.append((obs,u,mu,v))
        row = record(a)
        if trace:
            p = a.p
            row.update(q=p.q.clone(), target=p.targets.clone(), servo=p.ctrl.clone(),
                       taxels=a.forces.clone(), qvel=p.v.index_select(1,a.vidx),
                       impulse=p.armor.tensor.clone())
        rows.append(row)
    a.check()
    d = {k:torch.stack([r[k] for r in rows]) for k in rows[0]}
    x,u,mu,v = [torch.stack(y) for y in zip(*data)]
    r,alive,stats = score(d,a,config['goal_weight'])
    if not torch.isfinite(r).all() or not torch.isfinite(u).all():
        raise FloatingPointError('invalid rollout')
    assert (d['fresh'].sum(0)==length*2//5).all()
    summary = {k:int(z.sum()) if z.dtype==torch.bool else float(z.mean())
               for k,z in stats.items()}
    summary.update(n=n,seed=seed,servo_diff=float(a.servo_diff.max()),
                   action_diff=float(a.action_diff.max()))
    if trace:
        d.update(x=x,raw=u,mean=mu,initial=a.q0,template=a.template,start=a.start,
                 goal=a.goal,goal_cloud=a.goal_cloud,size=a.size,mass=a.mass,
                 yaw=a.yaw,initial_gap=a.first_gap,limits=a.p.limits,rate=a.p.rates,
                 **{'stat_'+k:z for k,z in stats.items()})
        return {k:z.cpu().numpy().copy() for k,z in d.items()},summary
    return (x,u,mu,v,r,alive),summary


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
    ids = alive.flatten().nonzero().flatten()
    x,u,old,adv,targets = [z.flatten(0,1)[ids] for z in (x,u,old,adv,targets)]
    adv = (adv-adv.mean())/adv.std().clamp_min(1e-6)
    logbase = -.5*((u-old)/sigma).square().sum(1)
    history=[]
    stopped = False
    asteps = 0
    for epoch in range(hp['epochs']):
        for ix in torch.randperm(len(x),device=x.device).split(hp['batch']):
            if len(ix)<64:
                continue
            mu,val = net(x[ix])
            ratio = (-.5*((u[ix]-mu)/sigma).square().sum(1)-logbase[ix]).exp()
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
                kl = .5*((old[ix]-mu)/sigma).square().sum(1).mean()
                history.append(torch.stack((obj.detach(),loss.detach(),kl,((ratio-1).abs()>.2).float().mean())))
        with torch.no_grad():
            kl = .5*((old-net.actor(x))/sigma).square().sum(1).mean().item()
            if kl > hp['max_kl']:
                stopped=True
    if kl>hp['max_kl']*1.15:
        ao.param_groups[0]['lr'] = max(5e-6,ao.param_groups[0]['lr']*.75)
    elif kl<hp['max_kl']*.45:
        ao.param_groups[0]['lr'] = min(hp['lr'],ao.param_groups[0]['lr']*1.15)
    out = dict(zip(('actor','value_loss','mean_kl','clip'),torch.stack(history).mean(0).tolist()))
    out.update(kl=kl,lr=ao.param_groups[0]['lr'],actor_steps=asteps,critic_steps=len(history),
               samples=len(x),sources=alive.sum((0,)).view(3,-1).sum(1).tolist())
    return out


def write(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8')


def save(root,name,obj):
    tmp=root/(name+'.tmp')
    torch.save(obj,tmp)
    os.replace(tmp,root/(name+'.pt'))


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('out',type=Path)
    cli.add_argument('--init',type=Path)
    cli.add_argument('--task',default='contact')
    for key,val in dict(seed=811000,n=128,rounds=80,length=120,batch=2048,epochs=4,every=8,
                        step=.006,sigma=.075,end_sigma=.035,goal_weight=.0,distance=.01,
                        jitter=1.,dr=.0,lr=.00015,v_lr=.0015,max_kl=.025,gamma=.975,lam=.92).items():
        cli.add_argument('--'+key,default=val,type=type(val))
    args=cli.parse_args()
    if args.rounds < 1 or args.every < 1 or args.step<=0 or min(args.sigma,args.end_sigma)<=0:
        cli.error('Positive rounds, interval, step and exploration required')
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    config={k:v for k,v in vars(args).items() if k not in ('out','init')}
    config.update(version=VERSION,kinds=KINDS,init=str(args.init.resolve()) if args.init else None)
    write(out/'config.json',config)
    (out/'source').mkdir()
    for file in HERE.glob('*.py'):
        shutil.copy2(file,out/'source'/file.name)
    plants=create_plants(args.n)
    torch.manual_seed(args.seed)
    net=Teacher().cuda()
    ao=torch.optim.Adam(net.actor.parameters(),lr=args.lr)
    vo=torch.optim.Adam(net.critic.parameters(),lr=args.v_lr)
    total=0
    if args.init:
        checkpoint=torch.load(args.init,weights_only=True,map_location='cuda:0')
        net.load_state_dict(checkpoint['model'])
        assert checkpoint['hash']==fingerprint(net)
        total=checkpoint['total']
        config.update(parent_hash=checkpoint['hash'],parent_total=total,
                      parent_iteration=checkpoint['iteration'],optimizers='restart')
        write(out/'config.json',config)
    def checkpoint_at(k):
        return dict(version=VERSION,iteration=k,total=total,model=net.state_dict(),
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
                     -.04*max(r['peak_N']-4,0)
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
        sigma=args.sigma*(args.end_sigma/args.sigma)**(k/max(args.rounds-1,1))
        for i,a in enumerate(plants):
            batches[a.kind],results[a.kind]=rollout(net,a,args.seed+3*k+i,config,noise=sigma)
            assert fingerprint(net)==before
        torch.manual_seed(args.seed+300000+k)
        stats=update(net,ao,vo,batches,sigma,config)
        total+=stats['actor_steps']
        save(out,'latest',checkpoint_at(k+1))
        log('train',k+1,results,update=stats,noise=sigma,before=before,after=fingerprint(net))
    write(out/'finished.json',dict(total=total,rounds=args.rounds,hash=fingerprint(net)))


if __name__=='__main__':
    main()
