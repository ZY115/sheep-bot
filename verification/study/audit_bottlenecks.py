"""Count fragile public paths on whole, pre-existing, no-item episodes."""
from pathlib import Path
import argparse
import json
import subprocess
import os
from record import BASE,readset,sha,write,indexed


def run(a):
    _,meta,games=readset(a.arm)
    assert meta['dataset'] in ('dev','pilot','screen16','unstructured')
    deal=BASE/meta['dataset']
    cfg={k:str(v)for k,v in meta['parameters'].items() if k.startswith('STUDY_')}
    assert all(sha(cfg['STUDY_'+k.upper()])==meta[k] for k in ('agent','other','height'))
    env={k:v for k,v in os.environ.items() if not k.startswith('STUDY_')}
    cases=indexed(deal/'manifest.csv')
    assert sha(deal/'all.ids')==meta['ids']
    assert all(sha(deal/f'{i}.txt')==r['sha256'] for i,r in cases.items())
    a.output.mkdir(exist_ok=False,parents=True)
    f=a.output/'observed.csv'
    subprocess.run([a.exe,deal,deal/'all.ids',f,str(a.jobs)],env={**env,**cfg},check=True)
    q=indexed(f)
    assert q.keys()==games.keys()
    for i,r in q.items():
        assert r['frames']==r['steps']
        assert all(r[k]==games[i][k]for k in ('steps','n','path'))
        for h in ('1','2','3'):
            assert int(r['trivial'])<=int(r['compatible'+h])<=int(r['frames'])-int(r['skip'])
            assert int(r['direct'+h])<=int(r['lost'+h])<=int(r['compatible'+h])
            assert int(r['other'+h])<=int(r['lost'+h])
        assert int(r['skip'])+int(r['fallback'])==sum(int(r[k]) for k in ('wide','overflow','limit'))
        assert int(r['avoidable'])<=int(r['subset'])
    names=list(next(iter(q.values())).keys())[4:]
    def total(key,ids):
        return dict(group=key,games=len(ids),**{k:sum(int(q[i][k])for i in ids)for k in names})
    totals=[total('all',q)]+[total(g,[i for i in q if cases[i]['group']==g])
                              for g in sorted(set(c['group']for c in cases.values()))]
    print(totals[0],flush=True)
    dest=a.output/'groups.csv'
    write(dest,totals)
    info=dict(arm=a.arm,exe=sha(a.exe),script=sha(__file__),jobs=a.jobs,games=meta['results'],
              manifest=meta['manifest'],ids=meta['ids'],trials=sha(f),totals=sha(dest))
    (a.output/'report.json').write_text(json.dumps(info,indent=2,sort_keys=True)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    p.add_argument('arm')
    p.add_argument('--jobs',type=int,default=1)
    p.add_argument('--exe',type=Path,default=BASE/'audit-bottlenecks4.exe')
    if not __debug__:raise RuntimeError('Run without -O')
    run(p.parse_args())
