"""Generate independent full-policy and batched-action paths for the late player.

Both executions see the same synthetic seed stream. Never read any
benchmark results, observed games, or reserved real examples.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
from decider import parameters
from run import sha,indexed

SPLITS={'verify':(64,3710815389,40,1),
        'check':(2048,3709939921,40,0),
        'train':(16384,3690401091,40,0)}
TEACHER='late12500u50d'


def collect(root,tag,exe,jobs):
    n,seed,rate,verify=SPLITS[tag]
    assert n>0 and 1<=jobs<=16
    setup=parameters(TEACHER)
    env={k:v for k,v in os.environ.items() if not k.startswith('STUDY_')}
    env.update(setup)
    binaries={key:sha(v) for key,v in setup.items() if v.endswith('.bin')}
    root.mkdir(exist_ok=True,parents=True)
    trials=[]
    info={}
    for suffix,p in [('-ref',0),('',rate)]:
        name=tag+suffix
        out=root/name
        config=dict(env=setup,binaries=binaries,name=name,exe=sha(exe),
                    params=dict(games=n,seed=seed,rate=p,verify=verify,jobs=jobs))
        record=out/'finished.json'
        if out.exists():
            if not record.exists():raise FileExistsError('Incomplete data at '+str(out))
        else:
            subprocess.run([exe,out,str(n),str(seed),str(jobs),str(p),str(verify)],env=env,check=True)
        assert json.loads((out/'params.json').read_text())==config['params']
        sample=indexed(out/'cases.csv')
        assert set(sample)==set(range(n))
        assert all(int(d['win'])==(d['steps']==d['n']) for d in sample.values())
        count=sum(int(d['rows']) for d in sample.values())
        assert (out/'records').stat().st_size==292*count and bool(p)==bool(count)
        assert binaries=={key:sha(v) for key,v in setup.items() if v.endswith('.bin')}
        config.update(cases=sha(out/'cases.csv'),offers=sha(out/'records'))
        if record.is_file():assert config==json.loads(record.read_text())
        else:record.write_text(json.dumps(config,sort_keys=True,indent=2)+'\n')
        info[name]=config
        trials.append(sample)
    a,b=trials
    for i,d in a.items():
        for k in ('win','path','n','steps'):assert d[k]==b[i][k],(i,k)
    sums={k:sum(int(d[k]) for d in b.values()) for k in ('win','rows','changed','rejoined','gain','cost')}
    (root/(tag+'.json')).write_text(json.dumps(dict(runs=info,summary=sums),indent=2)+'\n')
    print(tag,n,'matching trajectories',sums,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('exe',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('splits',nargs='+',choices=list(SPLITS))
    p.add_argument('--jobs',type=int,default=4)
    a=p.parse_args()
    for tag in a.splits:collect(a.out,tag,a.exe,a.jobs)
