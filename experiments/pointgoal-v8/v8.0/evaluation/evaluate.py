"""V8.0.1 paired closed-loop evaluation with independent metric and action checks."""
import argparse
import json
from pathlib import Path
import shutil
import numpy as np
import torch
from train import rollout, write, Teacher, fingerprint, create_plants, HERE
from metrics8 import acceptance, summarize, check_chain
from teacher import paired_features

AXES = ('+x','-x','+y','-y','+z','hold')


@torch.no_grad()
def verify_inputs(d,net,a,mode):
    # Recompute the inputs from the decision-time state, never the state after acting.
    from metrics8 import rotation
    q = np.concatenate((d['initial'][None],d['q'][:-1]),0)
    goal = d['goal_cloud']
    if mode=='wrong':
        goal = goal+(a.permuted-a.offset).cpu().numpy()[:,None]
    if mode=='stay':
        goal = goal-a.offset.cpu().numpy()[:,None]
    now = (d['template'][None]@np.swapaxes(rotation(q[:,:,-4:]),-1,-2)
           +q[:,:,None,-7:-4])
    x = d['x']
    net.eval()
    for j in range(0,len(q),10):
        pts = torch.from_numpy(now[j:j+10].reshape(-1,128,3))
        g = torch.from_numpy(goal).repeat(len(pts)//len(goal),1,1)
        feats = paired_features(pts,g).clamp(-5,5).view(-1,len(goal),12).numpy()
        np.testing.assert_allclose(feats,x[j:j+10,:,:12],atol=5e-5)
    if mode=='no_geom':
        np.testing.assert_array_equal(x[:,:,66:70],0.)
    else:
        gap = np.concatenate((d['initial_gap'][None],d['gap'][:-1]),0)
        np.testing.assert_allclose(x[:,:,66:68],(gap*140).clip(-5,5),atol=2e-6)
    np.testing.assert_allclose(x[:,:,12:24],((q[:,:,-19:-7]-d['initial'][None,:,-19:-7])*25).clip(-5,5),atol=2e-6)
    panels = np.concatenate((np.zeros_like(d['taxels'][:1]),d['taxels'][:-1]),0).clip(min=0).sum(-1)
    total = panels.sum(-1)
    sense = np.concatenate((np.log1p(3*panels.reshape(*panels.shape[:2],-1)),np.log1p(8*total),
                            np.tanh(2*np.diff(total,axis=0,prepend=total[:1]))),2).clip(-5,5)
    if mode=='zero':
        sense.fill(0)
    if mode=='shuffle':
        sense = np.roll(sense,1,axis=1)
    np.testing.assert_allclose(sense,x[:,:,70:88],atol=3e-5)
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
    cli.add_argument('--jitter',type=float,default=1.)
    cli.add_argument('--modes',nargs='+',default=['normal','wrong','zero','shuffle','stay'])
    cli.add_argument('--save',choices=['all','normal','stats'],default='normal')
    args = cli.parse_args()
    assert args.modes[0]=='normal' and set(args.modes)<=set(('normal','wrong','zero','shuffle','stay','no_geom'))
    root = args.out.resolve()
    root.mkdir(parents=True)
    ck = torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    config = dict(ck['config'])
    config.update(length=args.length,n=args.n,task=args.task,jitter=args.jitter,dr=args.dr,distance=args.distance)
    out = dict(version='8.0.1',checkpoint=str(args.checkpoint),hash=ck['hash'],iteration=ck['iteration'],
               actor_steps=ck['total'],config=config,modes=args.modes,seed=args.seed)
    write(root/'config.json',out)
    (root/'source').mkdir()
    for file in HERE.glob('*.py'):
        shutil.copy2(file,root/'source'/file.name)
    plants = create_plants(args.n)
    net = Teacher().cuda().eval()
    net.load_state_dict(ck['model'])
    assert ck['hash']==fingerprint(net)
    reports = {}
    for i,a in enumerate(plants):
        report = reports[a.kind] = {}
        for mode in args.modes:
            d,_ = rollout(net,a,args.seed+i,config,mode=mode,trace=True)
            chain = check_chain(d,config['step'])
            chain['network_max'] = verify_inputs(d,net,a,mode)
            stats = acceptance(d,a.kind)
            if mode=='normal':
                ref = {k:d[k] for k in ('goal','initial','initial_gap','rate','template','goal_cloud',
                                         'mass','size','fresh','raw','taxels')}
                original = stats
                if args.task=='pairs':
                    for k in ('initial','goal_cloud','template','mass','size'):
                        if k=='goal_cloud':
                            continue
                        for block in np.split(d[k],6)[1:]:
                            np.testing.assert_array_equal(block,d[k][:len(block)])
            else:
                for k,z in ref.items():
                    if k not in ('raw','taxels'):
                        np.testing.assert_array_equal(d[k],z)
            change = abs(d['raw']-ref['raw']).max(2)>1e-5
            different = change.any(0)
            entry = report[mode] = dict(all=summarize(stats),moving=summarize(stats,stats['active']),
                                        chain=chain,changed=int(different.sum()),
                                        better=int((original['mm']+.1<stats['mm']).sum()),
                                        worse=int((original['mm']>stats['mm']+.1).sum()))
            if args.task=='pairs':
                group = np.arange(args.n)//(args.n//6)
                entry['axes'] = {axis:summarize(stats,group==j) for j,axis in enumerate(AXES)}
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


if __name__=='__main__':
    main()
