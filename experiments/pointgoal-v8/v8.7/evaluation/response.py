"""V8.7. Estimate target response from held-out simulation records, without the policy."""
from pathlib import Path
import argparse
import json
import numpy as np
from compare import read,load_metrics,KINDS


def gain(target,actual):
    # Rows of A are actual axes, columns are input axes. Units mm/mm.
    x=np.column_stack((target[:,:2],np.ones(len(target))))
    coeff,_,rank,_=np.linalg.lstsq(x,actual[:,:2],rcond=None)
    if rank!=3:
        raise ValueError('Require a full set of planar input directions')
    residual=actual[:,:2]-x@coeff
    return dict(gain_xy=coeff[:2].T.tolist(),bias_xy_mm=coeff[2].tolist(),
                residual_rms_mm=float(np.sqrt(np.mean((residual**2).sum(-1)))))


def planar(v):
    target=v['target_mm']
    valid=(abs(target[:,2])<.01)&(np.linalg.norm(target[:,:2],axis=-1)>1.)
    u=target[valid,:2]
    x=v['actual_mm'][valid,:2]
    magnitude=np.linalg.norm(u,axis=1)
    direction=u/magnitude[:,None]
    projection=(x*direction).sum(1)
    side=abs(x[:,0]*direction[:,1]-x[:,1]*direction[:,0])
    margin=v['mm_max'][valid]
    angular=np.degrees(np.arctan2(side,projection))
    stable=v['success'][valid]
    return dict(n=len(x),success=int(stable.sum()),dual3=int(v['long'][valid].sum()),
                strict3=int((stable&v['long'][valid]).sum()),
                precise2=int((stable&v['long'][valid]&(margin<2.)&(v['cloud_max'][valid]<2.)).sum()),
                positive=int((projection>0).sum()),halfway=int((projection>=magnitude*.5).sum()),
                target_range_mm=[float(magnitude.min()),float(magnitude.max())],
                p50_degrees=float(np.median(angular)),p95_degrees=float(np.percentile(angular,95)),
                p95_side_mm=float(np.percentile(side,95)),mean_along_mm=float(projection.mean()),
                mean_error_mm=float(v['mm'][valid].mean()),mean_cloud_mm=float(v['cloud_mm'][valid].mean()),
                **gain(u,x))


def delayed(folder,kind,delay):
    """How far do opposite goals separate before vs after they are revealed?"""
    with np.load(folder/(kind+'_normal.npz')) as d:
        for k in ['initial','start','start_cloud','size','mass','template','rate']:
            lanes=np.split(d[k],6)
            for lane in lanes[1:]:
                np.testing.assert_array_equal(lane,lanes[0])
        x=d['x']
        actions=d['delta']
        pose=d['qobj'][:,:,:3]*1e3
        goals=d['goal']*1e3
    out={}
    for i,k in enumerate(['X','Y','Z']):
        a,b=np.split(pose,6,axis=1)[2*i:2*i+2]
        u,v=np.split(goals,6)[2*i:2*i+2]
        da,db=np.split(actions,6,axis=1)[2*i:2*i+2]
        diff=(a-b)[:,:,i]
        aim=(u-v)[:,i]
        assert (aim>0).all()
        after=(diff[delay:]/aim)>=.5
        reached=after.any(0)
        first=20*(1+np.argmax(after[:,reached],0))
        r=out[k]=dict(starts=len(aim),median_separation_mm=float(np.median(diff[-50:].mean(0))),
              median_response_gain=float(np.median(diff[-50:].mean(0)/aim)),
              half_response_starts=int(reached.sum()),
              median_first_half_ms=float(np.median(first)) if len(first) else None)
        if delay:
            xa,xb=np.split(x,6,axis=1)[2*i:2*i+2]
            np.testing.assert_array_equal(xa[0],xb[0])
            r.update(before_max_separation_mm=float(abs(diff[:delay]).max()),
                     before_max_action_gap_rad=float(abs(da[:delay]-db[:delay]).max()),
                     first_reveal_action_gap_rad=float(np.median(abs(da[delay]-db[delay]).max(-1))))
    return out


def turns(folder,kind,mode):
    v=load_metrics(folder,kind,mode)
    n=len(v['active'])//2
    out=dict(positive={},negative={})
    if kind=='sphere':
        assert not v['turning'].any()
        a=v['target_mm'][:,1]
        b=v['actual_mm'][:,1]
    else:
        assert v['turning'].all()
        a=v['requested_deg']
        b=v['actual_deg']
    assert (a[:n]>0).all()
    np.testing.assert_allclose(a[:n],-a[n:],atol=.0001)
    for name,ix in (('positive',slice(None,n)),('negative',slice(n,None))):
        out[name].update(n=n,goal=float(a[ix].mean()),response=float(b[ix].mean()),
                         success=int(v['success'][ix].sum()),stable=int(v['stable'][ix].sum()),
                         angular_error_deg=float(v['angle_deg'][ix].mean()),
                         cloud_mm=float(v['cloud_mm'][ix].mean()))
    gain=(b[:n]-b[n:])/(a[:n]-a[n:])
    out.update(units='mm' if kind=='sphere' else 'deg',n=2*n,
               median_gain=float(np.median(gain)),correct_sign=int(((a*b)>0).sum()),
               both_directions=int((v['success'][:n]&v['success'][n:]).sum()),
               success=int(v['success'].sum()),stable=int(v['stable'].sum()),
               turn_strict=int(v['turn_strict'].sum()) if kind!='sphere' else None)
    return out


def analyze(folder):
    cfg=read(folder/'config.json')
    assert cfg['hash']==read(folder/'finished.json')['hash']
    c=cfg['config']
    assert c['task'] in ('pairs','ring','turn')
    result=dict(checkpoint=cfg['checkpoint'],hash=cfg['hash'],seed=cfg['seed'],
                task=c['task'],delay_steps=c.get('delay_steps',0),modes={},separation={})
    if c['task']=='turn':
        result['modes']={m:{k:turns(folder,k,m) for k in KINDS} for m in cfg['modes']}
        return result
    for mode in cfg['modes']:
        result['modes'][mode]={k:planar(load_metrics(folder,k,mode)) for k in KINDS}
    if (folder/'box_normal.npz').exists() and c['task']=='pairs':
        result['separation']={k:delayed(folder,k,result['delay_steps']) for k in KINDS}
    return result


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    result=analyze(args.folder)
    with args.out.open('x',encoding='utf8') as f:
        json.dump(result,f,indent=2,allow_nan=False)
    for k,s in result['modes']['normal'].items():
        if result['task']=='turn':
            print(k,s['success'],'/',s['n'],'gain',round(s['median_gain'],3),
                  'strict orientation',s['turn_strict'])
            continue
        print(k,s['success'],'/',s['n'],'gain',np.array(s['gain_xy']).round(3).tolist(),
              'P95 perpendicular mm',round(s['p95_side_mm'],3),
              'median angle deg',round(s['p50_degrees'],2))


if __name__=='__main__':
    main()
