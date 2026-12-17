"""V8.2 Verify joint PPO histories and optional matched independent test folders."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from metrics8 import acceptance, check_chain

KINDS=('box','cylinder','sphere')


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def load(path):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    h=hashlib.sha256()
    for v in ck['model'].values():
        assert torch.isfinite(v).all()
        h.update(v.numpy().tobytes())
    assert ck['hash']==h.hexdigest()
    return ck


def trace(checkpoint):
    root=checkpoint.parent
    ck=load(checkpoint)
    config=read(root/'config.json')
    assert config==json.loads(json.dumps(ck['config'])) and tuple(config['kinds'])==KINDS
    events=[json.loads(s) for s in (root/'events.jsonl').read_text().splitlines()]
    init=load(root/'initial.pt')
    current=init['hash']
    total=init['total']
    prefix=[]
    if config['init'] is not None:
        parent=Path(config['init'])
        if not parent.exists():
            parent=root.parent/parent.parent.name/parent.name
        parent_data=load(parent)
        assert parent_data['hash']==config['parent_hash']
        if 'expanded_from' in config:
            assert config['expanded_hash']==current
            assert config['expanded_from']==88 and config['input_size']==104
            for k,original in parent_data['model'].items():
                new=init['model'][k]
                if k in ('actor.0.weight','critic.0.weight'):
                    assert new.size(1)==104 and not new[:,88:].count_nonzero()
                    new=new[:,:88]
                assert torch.equal(original,new)
        else:
            assert config['parent_hash']==current
        assert config['parent_total']==total
        if config.get('optimizers')=='resume':
            for key in ('actor_opt','critic_opt'):
                for i,state in parent_data[key]['state'].items():
                    assert int(state['step'])==config[key+'_offset']
                    for field,value in state.items():
                        assert torch.equal(value,init[key]['state'][i][field])
                assert parent_data[key]['param_groups']==init[key]['param_groups']
        prefix=trace(parent)
    else:
        assert total==0
    actor=critic=steps=0
    seen=set()
    counts=np.zeros(3,dtype=int)
    development=set()
    for e in events:
        assert tuple(e['results'])==KINDS
        if e['label']=='dev':
            assert current==e['hash']
            development.update(r['seed'] for r in e['results'].values())
            if 'extra_dev_seed' in config:
                for i,k in enumerate(KINDS):
                    r=e['pose_results'][k]
                    assert r['seed']==config['extra_dev_seed']+i
                    assert r['turn_goal']==(0 if k=='sphere' else config['n'])
                    development.add(r['seed'])
            continue
        if steps==ck['iteration']:
            break
        u=e['update']
        assert e['label']=='train' and current==e['before'] and current!=e['after']
        assert sum(u['sources'])==u['samples'] and min(u['sources'])>0
        counts+=u['sources']
        for r in e['results'].values():
            assert r['n']==config['n'] and r['action_diff']<=1e-6 and r['servo_diff']<=4e-6
            assert r['seed'] not in seen
            seen.add(r['seed'])
        actor+=u['actor_steps']
        critic+=u['critic_steps']
        total+=u['actor_steps']
        current=e['after']
        steps+=1
        assert total==e['total'] and e['iteration']==steps
    assert not development.intersection(seen)
    assert steps==ck['iteration'] and total==ck['total'] and current==ck['hash']
    for k,c in [('actor_opt',actor),('critic_opt',critic)]:
        if c:
            assert {int(s['step']) for s in ck[k]['state'].values()}=={c+config.get(k+'_offset',0)}
    return prefix+[dict(folder=root.name,checkpoint=checkpoint.name,version=ck['version'],
                        actor=actor,critic=critic,total_actor=total,rounds=steps,
                        n_each=steps*config['n'],valid_decisions=counts.tolist(),
                        hash=current,train_seeds=sorted(seen),dev_seeds=sorted(development))]


def verify_eval(folder,chain):
    cfg=read(folder/'config.json')
    summaries=read(folder/'summary.json')
    assert read(folder/'finished.json')['hash']==cfg['hash']==chain[-1]['hash']
    forbidden=set().union(*(z['train_seeds']+z['dev_seeds'] for z in chain))
    assert not forbidden.intersection(range(cfg['seed'],cfg['seed']+3))
    for k in KINDS:
        reports=summaries[k]
        assert list(reports)==cfg['modes']
        for mode,rep in reports.items():
            stem=folder/f'{k}_{mode}'
            with np.load(str(stem)+'_metrics.npz') as f:
                assert int(f['stable'].sum())==rep['all']['stable']
                assert int(f['success'].sum())==rep['all']['success']
                assert int(f['active'].sum())==rep['moving']['n']
                if stem.with_suffix('.npz').exists():
                    with np.load(stem.with_suffix('.npz')) as raw:
                        row={key:raw[key] for key in raw.files}
                    check_chain(row,cfg['config']['step'])
                    checked=acceptance(row,k)
                    for key,val in checked.items():
                        np.testing.assert_allclose(val,f[key],atol=2e-5,err_msg=k+' '+mode+' '+key)
                    if mode=='normal':
                        ref={key:row[key] for key in ('initial','size','goal','template','mass','goal_cloud','rate','fresh',
                             'target_rotation','turn_target') if key in row}
                    else:
                        for key,val in ref.items():
                            np.testing.assert_array_equal(val,row[key])
    return dict(folder=folder.name,seed=cfg['seed'],modes=cfg['modes'],hash=cfg['hash'])


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('checkpoint',type=Path)
    cli.add_argument('eval',type=Path,nargs='*')
    args=cli.parse_args()
    chain=trace(args.checkpoint)
    seeds=[s for z in chain for s in z['train_seeds']]
    assert len(seeds)==len(set(seeds))
    result=[verify_eval(folder,chain) for folder in args.eval]
    for z in chain:
        seeds=z.pop('train_seeds')
        z['training_range']=[min(seeds),max(seeds)] if seeds else []
    print(json.dumps(dict(chain=chain,evaluations=result),indent=2))


if __name__=='__main__':
    main()
