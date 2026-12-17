"""V8.7 paired closed-loop evaluation with independent metric and action checks."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from train import rollout, write, Teacher, fingerprint, create_plants, snapshot, VERSION
from metrics8 import acceptance, summarize, check_chain
from teacher import paired_features
from plant import SPANS

AXES = ('+x','-x','+y','-y','+z','hold')


@torch.no_grad()
def verify_inputs(d,net,a,mode,extra=False):
    # Recompute the inputs from the decision-time state, never the state after acting.
    from metrics8 import rotation
    q = np.concatenate((d['initial'][None],d['q'][:-1]),0)
    goal = d['goal_cloud']
    if mode=='wrong':
        if a.pose_task:
            goal=a.counter_cloud.cpu().numpy()
        else:
            goal = goal+(a.permuted-a.offset).cpu().numpy()[:,None]
    if mode=='stay':
        goal = d['start_cloud'] if a.pose_task else goal-a.offset.cpu().numpy()[:,None]
    now = (d['template'][None]@np.swapaxes(rotation(q[:,:,-4:]),-1,-2)
           +q[:,:,None,-7:-4])
    x = d['x']
    net.eval()
    for j in range(0,len(q),10):
        pts = torch.from_numpy(now[j:j+10].reshape(-1,128,3))
        g = torch.from_numpy(goal).repeat(len(pts)//len(goal),1,1)
        pending=min(10,max(0,int(d.get('delay_steps',0))-j))
        if pending:
            g[:pending*len(goal)]=torch.from_numpy(d['start_cloud']).repeat(pending,1,1)
        feats = paired_features(pts,g).clamp(-5,5).view(-1,len(goal),12).numpy()
        np.testing.assert_allclose(feats,x[j:j+10,:,:12],atol=5e-5)
    if mode=='no_geom':
        np.testing.assert_array_equal(x[:,:,66:70],0.)
    else:
        gap = np.concatenate((d['initial_gap'][None],d['gap'][:-1]),0)
        np.testing.assert_allclose(x[:,:,66:68],(gap*140).clip(-5,5),atol=2e-6)
    home=a.home.cpu().numpy()
    np.testing.assert_array_equal(home,d['policy_home'])
    np.testing.assert_allclose(x[:,:,12:24],((q[:,:,-19:-7]-home)*25).clip(-5,5),atol=2e-6)
    panels = np.concatenate((np.zeros_like(d['taxels'][:1]),d['taxels'][:-1]),0).clip(min=0).sum(-1)
    total = panels.sum(-1)
    sense = np.concatenate((np.log1p(3*panels.reshape(*panels.shape[:2],-1)),np.log1p(8*total),
                            np.tanh(2*np.diff(total,axis=0,prepend=total[:1]))),2).clip(-5,5)
    if mode in ('zero','zero_all'):
        sense.fill(0)
    if mode=='shuffle':
        sense = np.roll(sense,1,axis=1)
    if mode=='opposite_touch':
        blocks=np.split(sense,6,axis=1)
        sense=np.concatenate([blocks[j] for j in (1,0,3,2,5,4)],axis=1)
    np.testing.assert_allclose(sense,x[:,:,70:88],atol=3e-5)
    if x.shape[-1]==104:
        if not extra or mode=='no_extra':
            np.testing.assert_array_equal(x[:,:,88:],0.)
        else:
            def prev(key,first=None):
                z=d[key]
                start=np.zeros_like(z[:1]) if first is None else d[first][None]
                return np.concatenate((start,z[:-1]),0)
            anchor=(goal-d['start_cloud']).mean(1)*100
            anchor=np.broadcast_to(anchor[None],x[:,:,:3].shape).copy()
            anchor[:int(d.get('delay_steps',0))]=0
            geo=np.concatenate((prev('pad_delta').reshape(len(q),len(goal),6)*2000,
                                prev('midpoint','first_midpoint')*6,
                                prev('clearance','first_clearance')[:,:,None]*200),2)
            if mode=='no_geom':
                geo.fill(0)
            mass=np.broadcast_to(d['mass'][None,:,None],x[:,:,:1].shape)
            load=prev('pad_up_N')*2/(9.81*mass)
            if mode in ('zero_all','no_load'):
                load.fill(0)
            changed=np.concatenate((anchor,geo,(mass/.2-1.)*5,load),2).clip(-5,5)
            np.testing.assert_allclose(changed,x[:,:,88:],atol=4e-5)
    actor = net.actor
    y = actor(torch.from_numpy(x).to(a.p.device)).cpu().numpy()
    np.testing.assert_allclose(y,d['raw'],atol=3e-6)
    return float(abs(y-d['raw']).max())


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('checkpoint',type=Path)
    cli.add_argument('out',type=Path)
    cli.add_argument('--task',default='pairs')
    cli.add_argument('--n',type=int,default=120)
    cli.add_argument('--seed',type=int,required=True)
    cli.add_argument('--length',type=int,default=200)
    cli.add_argument('--dr',type=float,default=0.)
    cli.add_argument('--distance',type=float,default=.010)
    cli.add_argument('--mass_kg',type=float,default=.2)
    cli.add_argument('--jitter',type=float,default=1.)
    cli.add_argument('--round_jitter',type=float)
    cli.add_argument('--turn_rad',type=float,default=.048)
    cli.add_argument('--reach',type=float,default=0.,help='Fraction of ready joint posture at reset')
    cli.add_argument('--shift_y',type=float,default=0.,help='Additional world Y displacement in m at reset')
    cli.add_argument('--delay_steps',type=int,default=0,
                     help='Show the settled start cloud until the new goal arrives. Evaluation only.')
    cli.add_argument('--modes',nargs='+',default=['normal','wrong','zero','shuffle','stay'])
    cli.add_argument('--save',choices=['all','normal','stats'],default='normal')
    cli.add_argument('--pressure',action='store_true',help='Record cylinder floor normal impulse and first moments')
    args = cli.parse_args()
    if not 0<=args.delay_steps<=args.length-50:
        cli.error('Allow at least one complete second with the final goal')
    assert args.modes[0]=='normal' and set(args.modes)<=set(('normal','repeat','wrong','zero','shuffle','stay','no_geom','opposite_touch',
                                                           'no_extra','no_load','zero_all'))
    if 'opposite_touch' in args.modes and args.task!='pairs':
        cli.error('Opposite-target tactile intervention requires matched six-target starts')
    cfg=torch.load(args.checkpoint,map_location='cpu',weights_only=True)['config']
    run(args,create_plants(args.n,pressure=args.pressure or bool(cfg.get('pivot_weight'))))


def run(args,plants):
    """Reuse compiled physical models. Each rollout resets dynamics and all sensors."""
    assert [p.kind for p in plants]==['box','cylinder','sphere'] and all(p.n==args.n for p in plants)
    root = args.out.resolve()
    root.mkdir(parents=True)
    ck = torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    config = dict(ck['config'])
    config.update(length=args.length,n=args.n,task=args.task,jitter=args.jitter,dr=args.dr,
                  distance=args.distance,mass_kg=args.mass_kg,round_jitter=args.round_jitter,
                  delay_steps=args.delay_steps,turn_rad=getattr(args,'turn_rad',.048),
                  reach=getattr(args,'reach',0.),shift_y=getattr(args,'shift_y',0.))
    out = dict(version=ck['version'],evaluator_version=VERSION,floor_pressure=plants[1].floor is not None,
               checkpoint=str(args.checkpoint),hash=ck['hash'],iteration=ck['iteration'],
               actor_steps=ck['total'],config=config,modes=args.modes,seed=args.seed,
               changed_threshold_rad=1e-6)
    write(root/'config.json',out)
    snapshot(root)
    net = Teacher(ck['model']['actor.0.weight'].shape[1]).cuda().eval()
    net.load_state_dict(ck['model'])
    assert ck['hash']==fingerprint(net)
    reports = {}
    for i,a in enumerate(plants):
        report = reports[a.kind] = {}
        for mode in args.modes:
            d,_ = rollout(net,a,args.seed+i,config,mode=mode,trace=True)
            chain = check_chain(d,config['step'])
            chain['network_max'] = verify_inputs(d,net,a,mode,config.get('extra',False))
            stats = acceptance(d,a.kind)
            if mode=='normal':
                ref = {k:d[k] for k in ('goal','initial','initial_gap','rate','template','goal_cloud',
                                         'mass','size','fresh','raw','taxels','delta','start_cloud',
                                         'first_midpoint','first_clearance')}
                original = stats
                if args.task=='span':
                    for key in ('template','mass','size','rate','start','goal','goal_cloud'):
                        for block in np.split(d[key],len(SPANS))[1:]:
                            np.testing.assert_array_equal(block,d[key][:len(block)])
                if args.task in ('pairs','turn'):
                    blocks=6 if args.task=='pairs' else 2
                    for k in ('initial','template','mass','size','rate','initial_gap'):
                        for block in np.split(d[k],blocks)[1:]:
                            np.testing.assert_array_equal(block,d[k][:len(block)])
                    if args.task=='turn':
                        half=args.n//2
                        np.testing.assert_array_equal(d['turn_target'][:half],-d['turn_target'][half:])
                        np.testing.assert_array_equal(a.counter_cloud.cpu().numpy(),np.roll(d['goal_cloud'],half,axis=0))
            else:
                for k,z in ref.items():
                    if k not in ('raw','taxels','delta'):
                        np.testing.assert_array_equal(d[k],z)
            change = abs(d['delta']-ref['delta']).max(2)>out['changed_threshold_rad']
            different = change.any(0)
            entry = report[mode] = dict(all=summarize(stats),moving=summarize(stats,stats['active']),
                                        chain=chain,changed=int(different.sum()),
                                        better=int((original['mm']+.1<stats['mm']).sum()),
                                        worse=int((original['mm']>stats['mm']+.1).sum()))
            if args.task=='pairs':
                group = np.arange(args.n)//(args.n//6)
                entry['axes'] = {axis:summarize(stats,group==j) for j,axis in enumerate(AXES)}
            if args.task=='span':
                entry['spans']={}
                for value in SPANS:
                    mask=d['start_fraction']==value
                    assert mask.sum()==args.n//len(SPANS)
                    data=entry['spans'][str(value)]=summarize(stats,mask)
                    data['initial_gap_mm']=float(d['initial_gap'][mask].mean()*1000)
                    data['min_gap_mm']=float(d['gap'][:,mask].max(2).min(0).mean()*1000)
            if args.save=='all' or (args.save=='normal' and mode=='normal'):
                np.savez_compressed(root/f'{a.kind}_{mode}.npz',**d)
            np.savez_compressed(root/f'{a.kind}_{mode}_metrics.npz',**stats,
                                changed=different,first_change=np.where(different,change.argmax(0),-1))
            write(root/'summary.json',reports)
            s=entry['all']
            print(a.kind,mode,'stable/long/success',s['stable'],s['long'],s['success'],
                  'mm',round(s['mm'],3),'support',s['supported'],'changed',entry['changed'],flush=True)
        del ref
    assert ck['hash']==fingerprint(net)
    write(root/'finished.json',dict(hash=ck['hash'],kinds=list(reports),modes=args.modes))
    return reports


if __name__=='__main__':
    main()
