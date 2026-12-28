"""Additional development games to estimate generalization of small pilot changes."""
from collections import Counter
import argparse
import json
from data import ROOT,make_set,GROUPS
from run import BASE,indexed,sha
from rounds import ARMS,compare

SEED=1850907649
N=16000
DATA='screen16'
C=BASE/DATA
REF='vs16000n3'
RUN='screen-a'
EXE=ROOT/'out/levels.exe'


def check():
    assert sha(C/'manifest.csv')=='d40a2af09d7a56da505fae6b8163e7bf67179afe4ea3d48a4e5d68481065233e'
    data=indexed(C/'manifest.csv')
    assert Counter(r['group'] for r in data.values())==Counter({k:N//len(GROUPS) for k in GROUPS})
    assert len(data)==N
    used=set(); numbers=set()
    for name in ('dev','pilot','hold','lock','inspect',DATA):
        for r in indexed(BASE/name/'manifest.csv').values():
            assert r['sha256'] not in used and r['seed'] not in numbers
            used.add(r['sha256']); numbers.add(r['seed'])
    return data


def setup():
    assert not C.exists()
    assert sha(EXE)=='aad501d230e5aa66fed7540de92a73082fe1c4b31a0371a0cc4f66ed7c24aba0'
    make_set(C,ROOT,SEED,N//len(GROUPS),GROUPS,EXE)
    data=check()
    (C/'all.ids').write_text(''.join(f'{i}\n' for i in data))
    print(sha(C/'manifest.csv'),sha(C/'all.ids'),flush=True)


def screening(arms,build,jobs,out):
    check()
    assert sha(C/'all.ids')=='f09f634f695180a23d505144c5ffe42643b390472f94fedf36cc6afb534ae5fb'
    for name in arms:
        path=BASE/out/name
        ref=RUN+'/'+REF
        if not path.exists():
            compare(out,DATA,build,[name],jobs,None if out+'/'+name==ref else ref)
        config=json.loads((path/'meta.json').read_text())
        assert config['results']==sha(path/'games.csv') and config['build']==sha(BASE/build/'agent.json')
        assert config['manifest']==sha(C/'manifest.csv') and config['ids']==sha(C/'all.ids')
        assert config['exe']==sha(BASE/build/'agent.exe')
        assert set(indexed(path/'games.csv'))==set(indexed(C/'manifest.csv'))
        assert all(v==config['parameters'].get('STUDY_'+k,config['parameters'].get(k)) for k,v in ARMS[name].items())


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('arms',nargs='*')
    p.add_argument('--setup',action='store_true')
    p.add_argument('--build',default='v42')
    p.add_argument('--out',default=RUN)
    p.add_argument('--jobs',type=int,default=8)
    a=p.parse_args()
    if a.setup:setup()
    if a.arms:screening(a.arms,a.build,a.jobs,a.out)
