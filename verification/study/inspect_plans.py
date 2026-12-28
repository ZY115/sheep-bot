"""Fixed held-out comparison of proposals to continue a public plan."""
from collections import Counter
import argparse
import json
from data import ROOT,make_set,GROUPS
from run import BASE,indexed,pair,sha
from rounds import ARMS,compare

REF='vs16000n3'
LEARNED='wait1e10d0c650a0'
RULE='vs16000cn3'
SEED=1206326017
N=12800
DATA='inspect'
RUN='pausetest'
BUILD='v42'
EXE=ROOT/'out/levels.exe'
C=BASE/DATA
P=BASE/RUN


def design():
    return dict(seed=SEED,n=N,groups=list(GROUPS),manifest=sha(C/'manifest.csv'),
                generator=sha(EXE),build=sha(BASE/BUILD/'agent.json'),exe=sha(BASE/BUILD/'agent.exe'),
                arms={name:ARMS[name] for name in (REF,LEARNED,RULE)},
                models={v:sha(v) for v in ARMS[LEARNED].values() if isinstance(v,str) and v.endswith('.bin')})


def setup():
    assert not C.exists() and not P.exists()
    assert sha(EXE)=='aad501d230e5aa66fed7540de92a73082fe1c4b31a0371a0cc4f66ed7c24aba0'
    make_set(C,ROOT,SEED,N//len(GROUPS),GROUPS,EXE)
    data=indexed(C/'manifest.csv')
    assert Counter(r['group'] for r in data.values())==Counter({k:N//len(GROUPS) for k in GROUPS})
    assert len(data)==N
    used=set();numbers=set()
    for name in ('dev','pilot','hold','lock',DATA):
        for r in indexed(BASE/name/'manifest.csv').values():
            assert r['sha256'] not in used and r['seed'] not in numbers
            used.add(r['sha256']);numbers.add(r['seed'])
    (C/'all.ids').write_text(''.join(f'{i}\n' for i in data))
    P.mkdir(exist_ok=False)
    with (P/'design.json').open('x') as f:json.dump(design(),f,indent=2);f.write('\n')
    print(design(),flush=True)


def study(jobs):
    protocol=json.loads((P/'design.json').read_text())
    assert protocol==design()
    for name in (REF,LEARNED,RULE):
        sub=P/name
        if not sub.exists():compare(RUN,DATA,BUILD,[name],jobs,None if name==REF else RUN+'/'+REF)
        meta=json.loads((sub/'meta.json').read_text())
        assert sha(sub/'games.csv')==meta['results'] and meta['manifest']==protocol['manifest']
        assert meta['exe']==protocol['exe'] and meta['build']==protocol['build']
        assert len(indexed(sub/'games.csv'))==N


def estimate(d):
    taps=sum(int(r['steps']) for r in d.values())
    looks=sum(int(r['looks']) for r in d.values())
    wins=sum(int(r['win']) for r in d.values())
    assert all(int(r['invalid'])==0 for r in d.values())
    return dict(games=len(d),wins=wins,looks=looks,taps=taps,per_100=100*looks/taps)


def report():
    data={name:indexed(P/name/'games.csv') for name in (REF,LEARNED,RULE)}
    scores={name:estimate(d) for name,d in data.items()}
    delta=pair(data[REF],data[LEARNED])
    req=scores[LEARNED]['per_100']/scores[REF]['per_100']
    text=dict(scores=scores,primary=delta,request_ratio=req,passed=delta['ci95_pp'][0]>-1 and req<=.75,
              secondary=pair(data[RULE],data[LEARNED]))
    print(json.dumps(text))
    (P/'comparison.json').write_text(json.dumps(text,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['setup','study','report'])
    p.add_argument('--jobs',type=int,default=4)
    a=p.parse_args()
    if a.action=='setup':setup()
    else:
        if a.action=='study':study(a.jobs)
        report()
