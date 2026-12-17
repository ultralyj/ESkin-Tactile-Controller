"""V8.7. Compare deterministic evaluations, treating each initial world as one cluster."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

KINDS = ('box','cylinder','sphere')
AXES = ('+x','-x','+y','-y','+z','hold')


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def interval(vals, seed, repeats=3000):
    """Percentile interval over independent starts. All targets of a start stay together."""
    x=np.asarray(vals).astype(float)
    rng=np.random.default_rng(seed)
    indices=rng.integers(len(x),size=(repeats,len(x)))
    lo,hi=np.percentile(x[indices].mean(1),[2.5,97.5])
    return dict(mean=x.mean(),lo=lo,hi=hi,n=len(x))


def by_start(vals,paired,turn=False):
    if turn:
        return vals.reshape(2,-1).mean(0)
    if paired:
        return vals.reshape(6,-1)[:5].mean(0)
    return vals


def load_metrics(folder,kind,mode):
    with np.load(folder/f'{kind}_{mode}_metrics.npz') as src:
        return {k:src[k] for k in src.files}


def sustained(event):
    elapsed=np.arange(len(event))[:,None]+1
    run=elapsed-np.maximum.accumulate(np.where(event,0,elapsed),axis=0)
    return run.max(0)


def physical(folder,kind,mode,paired):
    """Impulse-grounded diagnostics from post-step velocities and interval forces."""
    file=folder/f'{kind}_{mode}.npz'
    if not file.exists():
        return None
    with np.load(file) as d:
        vz=d['velocity'][:,:,2]
        acceleration=np.diff(vz,axis=0,prepend=np.zeros_like(vz[:1]))/.020
        mass=d['mass']
        vertical=d['impulse'][:,:,:,1]/.020
        residual=abs((acceleration+9.81)*mass-vertical.sum(-1))
        pad=d['pad']
        clearance=d['clearance']
        contact=(pad>.001).all(-1)
        tick=np.argmax(contact,axis=0)+1
        touched=contact.any(0)
        up=d['pad_up_N'] if 'pad_up_N' in d else vertical[:,:,:2]
        share=up.sum(-1)/(9.81*mass)
        ground=vertical[:,:,8]
        force=d['force']
        if 'pad_delta' in d:
            motion=(d['pad_delta'][...,2]>=.005*.020).all(-1)
            loaded=(pad>5.).all(-1)
            gap=d['gap']
            issue=(d['hit']|d['off']|(d['shell']>.001).any(-1)|(d['other']>.001)
                   |(clearance<-.010)|(np.linalg.norm(d['move'],axis=2)>.080))
            drop=np.maximum.accumulate((clearance>.005)&~d['ground'],axis=0)&(d['ground']|(clearance<.001))
            valid=~np.maximum.accumulate(issue|drop,axis=0)
            work=loaded&motion&valid
            work_run=sustained(work)
            support_run=sustained((share>.8)&valid)
        if 'pad_up_N' in d:
            # Only expect exact agreement with the forearm sensor in shell-free worlds.
            no_shell=(d['shell']<=.001).all(-1)
            np.testing.assert_allclose(d['pad_up_N'][no_shell],vertical[:,:,:2][no_shell],atol=.0011)
        groups={k:g for k,g in zip(AXES,np.split(np.arange(len(mass)),6))} if paired else {}
        groups['all']=np.arange(len(mass))
        result={}
        for key,g in groups.items():
            hits=tick[g][touched[g]]
            result[key]=dict(first_both_ms=float(20*np.median(hits)) if hits.size else None,
                avg_share=float(share[-50:,g].mean()),avg_clear_mm=float(1e3*clearance[-50:,g].mean()),
                min_clear_mm=float(1e3*clearance[-50:,g].min(0).mean()),
                avg_up_N=float(up[-50:,g].sum(-1).mean()),
                support_surface_N=float(ground[-50:,g].mean()),
                p95_peak_N=float(np.percentile(force[:,g].max((0,2)),95)),
                force_residual_max_N=float(residual[:,g].max()),
                force_residual_p95_N=float(np.percentile(residual[:,g],95)))
            if 'pad_delta' in d:
                result[key].update(loaded_frames=int((loaded&valid)[:,g].sum()),
                    combined_frames=int(work[:,g].sum()),max_combined_ticks=int(work_run[g].max()),
                    combined_100ms=int((work_run[g]>=5).sum()),combined_200ms=int((work_run[g]>=10).sum()),
                    support80_100ms=int((support_run[g]>=5).sum()),
                    support80_200ms=int((support_run[g]>=10).sum()),
                    p95_compression_mm=float(np.percentile(-1000*gap[:,g].min((0,2)),95)))
            if 'contact_mid' in d:
                take=(d['contact_defined']&contact&valid)[-50:,g]
                radius=np.linalg.norm(d['contact_mid'][-50:,g,:2],axis=2)*1000
                result[key].update(alignment_frames=int(take.sum()),
                    median_lever_mm=float(np.median(radius[take])) if take.any() else None)
    return result


def report(folder):
    cfg=read(folder/'config.json')
    stats=read(folder/'summary.json')
    assert read(folder/'finished.json')['hash']==cfg['hash']
    paired=cfg['config']['task']=='pairs'
    obj=dict(folder=folder.name,version=cfg['config']['version'],checkpoint=cfg['checkpoint'],
             hash=cfg['hash'],task=cfg['config']['task'],seed=cfg['seed'],kinds={},totals={})
    for i,kind in enumerate(KINDS):
        rows=obj['kinds'][kind]={}
        ref=load_metrics(folder,kind,'normal')
        for mode,entry in stats[kind].items():
            v=load_metrics(folder,kind,mode)
            strict=v['long'] & v['success']
            precise=strict & (v['mm_max']<2.) & (v['cloud_max']<2.)
            masks=dict(all=np.ones_like(strict),moving=v['active'])
            if paired:
                masks.update({axis:j==np.arange(len(strict))//(len(strict)//6) for j,axis in enumerate(AXES)})
            for group,mask in masks.items():
                block=entry[group] if group in ('all','moving') else entry['axes'][group]
                block.update(strict3=int(strict[mask].sum()),precise2=int(precise[mask].sum()))
            shift=np.where(v['changed'],v['first_change'],-1)
            first=shift[shift>=0]
            row=rows[mode]=dict(changed=int(len(first)),
                earliest_change_tick=int(first.min()+1) if len(first) else None,
                all=entry['all'],moving=entry['moving'],axes=entry.get('axes'),
                physics=physical(folder,kind,mode,paired),chain=entry['chain'])
            if mode!='normal':
                for label,a in [('error_cost_mm',v['mm']-ref['mm']),
                                ('success_loss',ref['success']*1.-v['success']),
                                ('stable_loss',ref['stable']*1.-v['stable'])]:
                    row[label]=interval(by_start(a,paired,cfg['config']['task']=='turn'),cfg['seed']+i)
            total=obj['totals'].setdefault(mode,{})
            for split in ['all','moving']:
                part=total.setdefault(split,{})
                for key in ('n','success','stable','long','strict3','precise2','hard','drop','off','supported'):
                    part[key]=part.get(key,0)+entry[split].get(key,0)
                for key in ('mm','cloud_mm'):
                    part[key]=part.get(key,0.)+entry[split].get(key,0.)*entry[split]['n']
    for total in obj['totals'].values():
        for part in total.values():
            for key in ('mm','cloud_mm'):
                part[key]/=max(1,part['n'])
    return obj


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folders',nargs='+',type=Path)
    cli.add_argument('--out',type=Path,required=True)
    args=cli.parse_args()
    docs=[report(folder) for folder in args.folders]
    root=args.out.resolve()
    root.mkdir(parents=True,exist_ok=False)
    (root/'summary.json').write_text(json.dumps(docs,allow_nan=False,indent=2),encoding='utf8')
    rows=[]
    for doc in docs:
        for kind,results in doc['kinds'].items():
            for mode,o in results.items():
                for label,s in dict(all=o['all'],moving=o['moving'],**(o['axes'] or {})).items():
                    if s['n']==0:
                        continue
                    row=dict(folder=doc['folder'],version=doc['version'],seed=doc['seed'],
                             kind=kind,mode=mode,group=label)
                    row.update({k:s[k] for k in ('n','free','stable','long','success','strict3','precise2','mm','cloud_mm',
                               'p95_mm','angle_deg','along_mm','pressure','peak','hard','off','drop','supported')})
                    if 'turn_strict' in s:
                        row.update(turning=s['turning'],turn_strict=s['turn_strict'],angle_max_deg=s['angle_max_deg'])
                    row.update((o['physics'] or {}).get(label,{}))
                    rows.append(row)
        print(doc['folder'],[(m,q['moving']['success'],q['moving']['n'],
              round(q['moving']['mm'],3),q['all']['stable']) for m,q in doc['totals'].items()])
    with (root/'metrics.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    main()
