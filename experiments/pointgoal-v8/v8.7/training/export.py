"""Portable simulation actor v8.4, testable without running MuJoCo or a robot."""
import argparse
import hashlib
import json
from pathlib import Path
from typing import Optional
import shutil
import numpy as np
import torch
from torch import nn
from audit import KINDS,load
from metrics8 import rotation,check_chain


class PointTeacher(nn.Module):
    """Inputs are in the fixed simulation frame, arm order left then right."""
    def __init__(self,weights,home,step,extra=False):
        super().__init__()
        self.width=int(weights['actor.0.weight'].size(1))
        self.extra=bool(extra)
        assert self.width in (88,104) and (not extra or self.width==104)
        self.actor=nn.Sequential(nn.Linear(self.width,128),nn.Tanh(),nn.Linear(128,96),nn.Tanh(),nn.Linear(96,12))
        self.actor.load_state_dict({k[6:]:v for k,v in weights.items() if k.startswith('actor.')})
        self.register_buffer('home',torch.tensor(home,dtype=torch.float32))
        self.register_buffer('scale',torch.tensor([50.,2.,2.]))
        self.step=float(step)

    def forward(self,now,goal,q,dq,target,last_delta,twist,gap,prev_gap,taxels,prev_total,
                start_cloud:Optional[torch.Tensor]=None,pad_delta:Optional[torch.Tensor]=None,
                midpoint:Optional[torch.Tensor]=None,clearance:Optional[torch.Tensor]=None,
                mass:Optional[torch.Tensor]=None,pad_up_N:Optional[torch.Tensor]=None):
        center=now.mean(1)
        local=now-center[:,None]
        diff=goal-now
        rot=torch.linalg.cross(local,diff).mean(1)
        extent=local.square().mean(1).sqrt()
        point=torch.cat((diff.mean(1)*100,rot*300,extent*5,center*self.scale),1)
        body=torch.cat(((q-self.home)*25,dq*4,(target-q)*60,last_delta*200,
                        twist[:,:3]*15,twist[:,3:]*3),1)
        geom=torch.cat((gap*140,(gap-prev_gap)*800),1)
        force=taxels.clamp_min(0).sum(-1)
        total=force.sum(-1)
        sense=torch.cat(((force.flatten(1)*3).log1p(),(total*8).log1p(),
                         ((total-prev_total)*2).tanh()),1)
        obs=torch.cat((point,body,geom,sense),1).clamp(-5,5)
        if self.width==104:
            if self.extra:
                assert start_cloud is not None
                assert pad_delta is not None
                assert midpoint is not None
                assert clearance is not None
                assert mass is not None
                assert pad_up_N is not None
                anchor=(goal-start_cloud).mean(1)*100
                more=torch.cat((anchor,pad_delta.flatten(1)*2000,midpoint*6,clearance*200,
                                (mass/.2-1.)*5,pad_up_N*2/(mass*9.81)),1).clamp(-5,5)
            else:
                more=torch.zeros_like(obs[:,:16])
            obs=torch.cat((obs,more),1)
        return self.step*torch.tanh(self.actor(obs))


def shifted(first,rows):
    return np.concatenate((first[None],rows[:-1]),0)


def inputs(d,extra=False):
    post=d['q']
    q=shifted(d['initial'],post)
    arm0=d['initial'][:,-19:-7]
    zeros=np.zeros_like(arm0)
    panel=shifted(np.zeros_like(d['taxels'][0]),d['taxels'])
    gap=shifted(d['initial_gap'],d['gap'])
    total=panel.clip(min=0).sum((-1,-2))
    now=d['template'][None]@np.swapaxes(rotation(q[:,:,-4:]),-1,-2)+q[:,:,None,-7:-4]
    goal=np.broadcast_to(d['goal_cloud'][None],now.shape)
    if 'delay_steps' in d:
        goal=goal.copy()
        goal[:int(d['delay_steps'])]=d['start_cloud']
    data=dict(now=now,goal=goal,
                q=q[:,:,-19:-7],dq=shifted(zeros,d['qvel']),target=shifted(arm0,d['target']),
                last_delta=shifted(zeros,d['delta']),twist=shifted(zeros[:,:6],d['velocity']),
                gap=gap,prev_gap=shifted(d['initial_gap'],gap),taxels=panel,
                prev_total=shifted(np.zeros_like(total[0]),total))
    if extra:
        data.update(start_cloud=np.broadcast_to(d['start_cloud'][None],now.shape),
                    pad_delta=shifted(np.zeros_like(d['pad_delta'][0]),d['pad_delta']),
                    midpoint=shifted(d['first_midpoint'],d['midpoint']),
                    clearance=shifted(d['first_clearance'],d['clearance'])[:,:,None],
                    mass=np.broadcast_to(d['mass'][None,:,None],(*q.shape[:2],1)),
                    pad_up_N=shifted(np.zeros_like(d['pad_up_N'][0]),d['pad_up_N']))
    return data


@torch.no_grad()
def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('checkpoint',type=Path)
    cli.add_argument('eval',type=Path)
    cli.add_argument('out',type=Path)
    a=cli.parse_args()
    torch.set_num_threads(4)
    ck=load(a.checkpoint)
    cfg=json.loads((a.eval/'config.json').read_text())
    assert ck['hash']==cfg['hash']
    out=a.out.resolve()
    out.mkdir(parents=True)
    shutil.copy2(a.checkpoint,out/'teacher.pt')
    shutil.copy2(Path(__file__).with_name('check_export.py'),out/'check_export.py')
    extra=ck['config'].get('extra',False)
    info=dict(version=ck['version'],iteration=ck['iteration'],total=ck['total'],hash=ck['hash'],extra=extra,
              source=str(a.checkpoint),evaluation=str(a.eval),control_step_s=.02,
              max_delta_rad=ck['config']['step'],checks={})
    samples={}
    for i,k in enumerate(KINDS):
        with np.load(a.eval/(k+'_normal.npz')) as f:
            d={key:f[key] for key in f.files}
        check_chain(d,ck['config']['step'])
        inp=inputs(d,extra)
        if i==0:
            home=d['initial'][0,-19:-7]
            info['home']=home.tolist()
            info['inputs']={key:list(v.shape[2:]) for key,v in inp.items()}
            actor=PointTeacher(ck['model'],home,ck['config']['step'],extra).eval()
            portable=torch.jit.script(actor)
            portable.save(str(out/'actor.ts'))
            portable=torch.jit.load(str(out/'actor.ts'),map_location='cpu').eval()
        np.testing.assert_array_equal(d['initial'][:,-19:-7],np.broadcast_to(home,d['initial'][:,-19:-7].shape))
        max_error=0.
        for t in range(0,len(d['q']),16):
            xs=[torch.from_numpy(z[t:t+16].reshape(-1,*z.shape[2:]).copy()) for z in inp.values()]
            y=portable(*xs).numpy().reshape(-1,d['q'].shape[1],12)
            target=d['delta'][t:t+16]
            np.testing.assert_allclose(y,target,atol=2e-6,rtol=1e-5)
            max_error=max(max_error,float(np.max(np.abs(y-target))))
        info['checks'][k]=dict(max_error_rad=max_error,decisions=int(np.prod(d['q'].shape[:2])))
        for key,val in dict(**inp,expected=d['delta']).items():
            samples.setdefault(key,[]).append(val[[0,10,len(val)//2,-1],0])
    np.savez_compressed(out/'examples.npz',**{k:np.concatenate(v,axis=0) for k,v in samples.items()})
    info['sha256']={name:hashlib.sha256((out/name).read_bytes()).hexdigest()
                    for name in ['actor.ts','teacher.pt','examples.npz']}
    (out/'verification.json').write_text(json.dumps(info,indent=2),encoding='utf8')
    print(info['checks'])


if __name__=='__main__':
    main()
