"""Rank plan schedules using synthetic levels. Compare actual pixels separately."""
import argparse
import json
import os
from pathlib import Path
import subprocess
from decider import parameters
from run import BASE,indexed,sha

def stats(path):
    d=indexed(path)
    wins={i:r for i,r in d.items() if r['win']=='1'}
    def rate(group,k):
        n=sum(int(r['steps']) for r in group.values())
        return round(100*sum(float(r[k]) for r in group.values())/max(1,n),3)
    return dict(wins=len(wins),n=len(d),won_seconds=rate(wins,'seconds'),
                **{k:rate(d,k) for k in ('bursts','single','paired','saturated','cuts','looks',
                                         'waited','reaction','seconds')})

def run(args):
    source=BASE/args.dataset
    folder=BASE/args.out
    folder.mkdir(exist_ok=False)
    manifest=indexed(source/'manifest.csv')
    for k,row in manifest.items():assert sha(source/f'{k}.txt')==row['sha256']
    log=dict(dataset=args.dataset,manifest=sha(source/'manifest.csv'),jobs=args.jobs,
             build=sha(args.exe),results={})
    for arm in args.arms:
        env={k:v for k,v in os.environ.items() if not k.startswith('STUDY_')}
        params=parameters(arm)
        env.update(params)
        target=folder/f'{arm}.csv'
        subprocess.run([args.exe,source,source/'all.ids',target,str(args.jobs)],check=True,env=env)
        result=stats(target)
        assert result['n']==len(manifest)
        print(arm,result,flush=True)
        log['results'][arm]=dict(params=params,stats=result,sha=sha(target))
        (folder/'meta.json').write_text(json.dumps(log,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('exe',type=Path)
    p.add_argument('out')
    p.add_argument('arms',nargs='+')
    p.add_argument('--jobs',type=int,default=16)
    p.add_argument('--dataset',choices=('dev','pilot'),default='dev')
    run(p.parse_args())
