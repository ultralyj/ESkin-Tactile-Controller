"""V8.7 Reuse the same three physical models across held-out evaluations."""
import argparse
from pathlib import Path
from types import SimpleNamespace
from train import create_plants,write
from evaluate import run
from audit import read,trace
from response import analyze


SCENARIOS=dict(
    axes=dict(),
    ring=dict(task='ring'),
    late=dict(delay_steps=50),
    farther=dict(task='ring',distance=.015),
    contact1kg=dict(task='contact',length=330,mass_kg=1.,dr=0.,round_jitter=1.,
                    modes=['normal','zero_all']),
    stress1kg=dict(mass_kg=1.,dr=0.,round_jitter=1.),
    turn=dict(task='turn'),
)


def plan(args):
    roots=[]
    if args.n<6 or args.n%6 or len(set(args.cases))!=len(args.cases):
        raise ValueError('Choose distinct cases, with n divisible by six')
    for name in args.cases:
        # Stable offset even if the user chooses a subset or changes case order.
        offset=10*list(SCENARIOS).index(name)
        config=dict(checkpoint=args.checkpoint,out=args.out/name,
                    seed=args.seed+offset,task='pairs',n=args.n,dr=1.,round_jitter=5.,jitter=1.,
                    length=250,distance=.010,mass_kg=.2,delay_steps=0,
                    modes=['normal','wrong'],save=args.save)
        config.update(SCENARIOS[name])
        if args.normal_only:
            config['modes']=['normal']
        roots.append(SimpleNamespace(**config))
    return roots


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('checkpoint',type=Path)
    cli.add_argument('out',type=Path)
    cli.add_argument('--seed',type=int,required=True)
    cli.add_argument('--cases',nargs='+',choices=list(SCENARIOS),default=['ring','late','farther'])
    cli.add_argument('--save',choices=['stats','normal','all'],default='normal')
    cli.add_argument('--normal_only',action='store_true')
    cli.add_argument('--n',type=int,default=96)
    args=cli.parse_args()
    jobs=plan(args)
    chain=trace(args.checkpoint)
    original=chain[-1]['hash']
    seen=set().union(*(stage['train_seeds']+stage['dev_seeds'] for stage in chain))
    assert not any(seen.intersection(range(job.seed,job.seed+3)) for job in jobs)
    args.out.mkdir(parents=True,exist_ok=False)
    results=dict(hash=original,cases={})
    plants=create_plants(args.n)
    for job in jobs:
        print('Evaluating',job.out.name,job.seed,flush=True)
        reports=run(job,plants)
        assert read(job.out/'finished.json')['hash']==original
        result=results['cases'][job.out.name]=dict(seed=job.seed,task=job.task,summary={})
        for mode in job.modes:
            result['summary'][mode]={k:{i:q[mode]['all'][i] for i in
                ['n','stable','success','hard','drop','mm','cloud_mm']} for k,q in reports.items()}
        if job.task in ('pairs','ring','turn'):
            detail=analyze(job.out)
            write(job.out/'response.json',detail)
            if job.task=='turn':
                result['turn']=detail['modes']
            else:
                result['planar']={mode:{k:d['success'] for k,d in row.items()} for mode,row in detail['modes'].items()}
        write(args.out/'bench.json',results)
    write(args.out/'finished.json',dict(hash=original,cases=args.cases))


if __name__=='__main__':
    main()
