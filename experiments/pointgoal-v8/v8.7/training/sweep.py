"""V8.7. Joint PPO with one policy per variant, matched starts and exploration."""
import argparse
import copy
import json
import math
from pathlib import Path
import re
import shutil
import time
import torch
from train import (snapshot,KINDS,VERSION,build_teacher,create_plants,fingerprint,load_quality,
                   rollout,save,update,write)


def profiles(path):
    rows=json.loads(path.read_text(encoding='utf8'))
    if not isinstance(rows,list) or not rows:
        raise ValueError('Expected one or more reward profiles')
    result={}
    for row in rows:
        name=row['name']
        if not re.fullmatch(r'[A-Za-z][a-zA-Z0-9_]{0,39}',name) or name in result:
            raise ValueError('Use distinct short profile names')
        mandatory={'name','goal_weight','load_weight'}
        accepted={'surface_weight','pressure_limit','path_weight','extra','traction_weight','depth_weight',
                  'alignment_weight','rotation_weight'}
        if not mandatory<=set(row) or set(row)-mandatory-accepted:
            raise ValueError(f'Unknown or missing fields in {name}')
        params={k:float(v) for k,v in row.items() if k!='name'}
        if not all(math.isfinite(v) and v>=0 for v in params.values()):
            raise ValueError(name)
        if 'extra' in params:
            if params['extra'] not in (0.,1.):
                raise ValueError('extra must be 0 or 1')
            params['extra']=bool(params['extra'])
        result[name]=params
    return result


def quality(results,pose=None):
    # V8.5. Rank by physical performance, identical across reward variants.
    # No bonus for a single high impulse or an isolated lift-and-drop.
    parts=[]
    for row in results.values():
        n=row['n']
        parts.append((row['stable']+2.*row['success']-2.*row['lost'])/n+.3*row['bilateral']
                     -.01*row['gap_mm']-.02*(row['err_mm']+row['cloud_mm'])
                     -.04*max(row['peak_N']-16,0)+load_quality(row))
    grade=min(parts)+sum(parts)/len(parts)
    if pose is not None:
        # A homogeneous sphere has only translation targets.
        turns=[pose[k] for k in ('box','cylinder')]
        assert all(r['turn_goal']==r['n'] for r in turns)
        frac=[r['turn_success']/r['n'] for r in turns]
        grade+=.4*(min(frac)+sum(frac)/2.)-.01*sum(r['cloud_mm'] for r in turns)
    return grade


class Run:
    def __init__(self,folder,config,initial,parent):
        self.folder=folder
        self.config=config
        self.net=copy.deepcopy(initial)
        assert fingerprint(self.net)==fingerprint(initial)
        self.actor=torch.optim.Adam(self.net.actor.parameters(),lr=config['lr'])
        self.critic=torch.optim.Adam(self.net.critic.parameters(),lr=config['v_lr'])
        self.total=parent['total'] if parent else 0
        self.best=-math.inf
        folder.mkdir()
        write(folder/'config.json',config)
        snapshot(folder)
        save(folder,'initial',self.checkpoint(0))

    def checkpoint(self,k):
        return dict(version=VERSION,iteration=k,total=self.total,model=self.net.state_dict(),
                    actor_opt=self.actor.state_dict(),critic_opt=self.critic.state_dict(),
                    hash=fingerprint(self.net),config=self.config)

    def log(self,event):
        with (self.folder/'events.jsonl').open('a',encoding='utf8') as f:
            f.write(json.dumps(event,allow_nan=False)+'\n')

    def accept(self,label,k,records,metrics,before,sigma,start,pose=None):
        assert fingerprint(self.net)==before
        extra={}
        if label=='dev':
            ck=self.checkpoint(k)
            save(self.folder,'round%04d'%k,ck)
            v=quality(metrics,pose)
            if v>self.best:
                self.best=v
                save(self.folder,'best',ck)
                write(self.folder/'best.json',dict(iteration=k,value=v,hash=before,results=metrics))
            extra=dict(hash=before,value=v)
            if pose:
                extra.update(pose_results=pose)
        else:
            torch.manual_seed(self.config['shuffle_seed']+k-1)
            stats=update(self.net,self.actor,self.critic,records,sigma,self.config)
            self.total+=stats['actor_steps']
            extra=dict(noise=sigma,before=before,after=fingerprint(self.net),update=stats)
            save(self.folder,'latest',self.checkpoint(k))
        info=dict(label=label,iteration=k,total=self.total,seconds=round(time.monotonic()-start,2),
                  results=metrics,**extra)
        self.log(info)
        print(self.folder.name,label,k,info['seconds'],
              [(z['stable'],z['success'],z['z_air'],round(z['z_share'],2),round(z['err_mm'],2))
               for z in metrics.values()],flush=True)


def gather(runs,plants,k,dev,sigma,start):
    configs=[dict(r.config) for r in runs]
    if dev:
        for c in configs:
            c.update(task='pairs',length=c['dev_length'])
    seed=809200 if dev else configs[0]['seed']+3*(k-1)
    nets=[r.net for r in runs]
    before=[fingerprint(net) for net in nets]
    batches=[{} for _ in runs]
    metrics=[{} for _ in runs]
    for i,a in enumerate(plants):
        packed=rollout(nets,a,seed+i,configs,noise=sigma)
        for j,(batch,stats) in enumerate(packed):
            assert fingerprint(nets[j])==before[j]
            batches[j][a.kind]=batch
            metrics[j][a.kind]=stats
            if j and k<=1 and len(set(before))==1:
                # Independent worlds can exhibit small GPU solver roundoff.
                torch.testing.assert_close(batch[1][0],packed[0][0][1][0],atol=1e-6,rtol=1e-6)
                assert stats['seed']==packed[0][1]['seed']
    extra=[None for _ in runs]
    if dev and runs[0].config['task']=='diverse':
        extra=[{} for _ in runs]
        for cfg in configs:
            cfg.update(task='turn')
        for i,a in enumerate(plants):
            for j,(_,values) in enumerate(rollout(nets,a,809210+i,configs,noise=0.)):
                extra[j][a.kind]=values
                assert fingerprint(nets[j])==before[j]
    for j,run in enumerate(runs):
        run.accept('dev' if dev else 'train',k,batches[j],metrics[j],before[j],sigma,start,extra[j])


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('out',type=Path)
    cli.add_argument('--profiles',type=Path,required=True)
    cli.add_argument('--init',type=Path)
    cli.add_argument('--task',default='loadmix')
    cli.add_argument('--round_jitter',type=float)
    cli.add_argument('--turn_rad',type=float,default=.048)
    cli.add_argument('--rho',type=float,default=0.)
    cli.add_argument('--bootstrap',action=argparse.BooleanOptionalAction,default=True)
    for key,val in dict(seed=821000,n=96,rounds=64,length=125,dev_length=150,batch=2048,
                        epochs=4,every=8,step=.006,sigma=.08,end_sigma=.035,distance=.010,
                        jitter=1.,dr=.5,mass_kg=.2,lr=.00016,v_lr=.0015,
                        max_kl=.025,gamma=.975,lam=.92,rest=3.,reward_scale=1.).items():
        cli.add_argument('--'+key,default=val,type=type(val))
    a=cli.parse_args()
    if min(a.rounds,a.every,a.n,a.epochs,a.sigma,a.end_sigma,a.step,a.reward_scale)<=0 or a.n%6:
        cli.error('Use positive parameters and a per-object batch divisible by six')
    recipe=profiles(a.profiles)
    root=a.out.resolve()
    root.mkdir(parents=True,exist_ok=False)
    shutil.copy2(a.profiles,root/'profiles.json')
    p=vars(a)
    common={k:v for k,v in p.items() if k not in ('out','init','profiles')}
    common.update(version=VERSION,kinds=KINDS,init=str(a.init.resolve()) if a.init else None,
                  shuffle_seed=a.seed+300000,groups=list(recipe),dev_task='pairs')
    if a.task=='diverse':
        common.update(extra_dev_task='turn',extra_dev_seed=809210)
    plants=create_plants(a.n*len(recipe))
    torch.manual_seed(a.seed)
    parent=None
    if a.init:
        parent=torch.load(a.init,map_location='cuda:0',weights_only=True)
        common.update(parent_hash=parent['hash'],parent_total=parent['total'],
                      parent_iteration=parent['iteration'],optimizers='restart')
    for params in recipe.values():
        params.setdefault('extra',bool(parent and parent['config'].get('extra')))
    net=build_teacher(common,parent,any(p['extra'] for p in recipe.values()))
    runs=[Run(root/name,dict(common,profile=name,**params),net,parent)
          for name,params in recipe.items()]
    start=time.monotonic()
    gather(runs,plants,0,True,0.,start)
    for k in range(1,a.rounds+1):
        sigma=a.sigma*(a.end_sigma/a.sigma)**((k-1)/max(1,a.rounds-1))
        gather(runs,plants,k,False,sigma,start)
        if k%a.every==0 or k==a.rounds:
            gather(runs,plants,k,True,0.,start)
        if a.rest>0 and k%4==0 and k<a.rounds:
            time.sleep(a.rest)
    for run in runs:
        write(run.folder/'finished.json',dict(total=run.total,rounds=a.rounds,hash=fingerprint(run.net)))
    write(root/'finished.json',dict(groups=list(recipe),rounds=a.rounds,seconds=time.monotonic()-start))


if __name__=='__main__':
    main()
