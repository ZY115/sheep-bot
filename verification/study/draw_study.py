"""Out-of-sample test of the draw rule and a condition on tray contents."""
from collections import Counter
import argparse
import json
from screening import EXE,ROOT,GROUPS,make_set
from rounds import compare
from run import BASE,indexed,sha,pair
from record import write

START=1059078321
BLOCK=16000
DATA='open64'
SRC=BASE/DATA
ARMS=('slack6500u50z0d','draw1f0m0b3','draw1f16m0b3','late12500u50d')


def prepare():
    # Preserve the normal level generator. Generate disjoint shuffles of
    # 16k to bound peak space for the in-memory list of all card tuples.
    assert sha(EXE)=='aad501d230e5aa66fed7540de92a73082fe1c4b31a0371a0cc4f66ed7c24aba0'
    SRC.mkdir(exist_ok=False)
    records=[]
    for a in range(4):
        tmp=SRC/f'input-{a}'
        make_set(tmp,ROOT,START+a*BLOCK,BLOCK//len(GROUPS),GROUPS,EXE)
        field=indexed(tmp/'manifest.csv')
        assert len(field)==BLOCK
        for j in range(BLOCK):
            r=field[j]
            index=j+a*BLOCK
            target=SRC/f'{index}.txt'
            source=tmp/f'{j}.txt'
            assert index==len(records) and not target.exists() and sha(source)==r['sha256']
            assert target.resolve().parent==SRC.resolve() and source.resolve().parent==tmp.resolve()
            source.rename(target)
            records.append(dict(r,case=index))
        print('assembled',len(records),flush=True)
    write(SRC/'manifest.csv',records)
    (SRC/'all.ids').write_text(''.join(f'{j}\n' for j in range(len(records))))


def verify():
    data=indexed(SRC/'manifest.csv')
    n=BLOCK*4
    assert set(data)==set(range(n)) and list(map(int,(SRC/'all.ids').read_text().split()))==list(range(n))
    assert {int(r['seed']) for r in data.values()}==set(range(START,START+n))
    assert Counter(r['group'] for r in data.values())==Counter({g:n//10 for g in GROUPS})
    unique={r['sha256'] for r in data.values()}
    assert len(unique)==n
    for tag in ['dev','pilot','hold','lock','inspect','screen16','unstructured']:
        for r in indexed(BASE/tag/'manifest.csv').values():
            assert int(r['seed']) not in range(START,START+n) and r['sha256'] not in unique
    print('manifest',sha(SRC/'manifest.csv'),'index',sha(SRC/'all.ids'),flush=True)


def run(a):
    verify()
    assert sha(SRC/'manifest.csv')==a.digest
    home=BASE/a.out
    ref=a.out+'/'+ARMS[0]
    for i,name in enumerate(ARMS):
        dest=home/name
        if not dest.exists():
            compare(a.out,DATA,a.build,[name],a.jobs,ref if i else None)
        config=json.loads((dest/'meta.json').read_text())
        assert config['exe']==sha(BASE/a.build/'agent.exe') and config['manifest']==a.digest
        assert config['results']==sha(dest/'games.csv') and config['ids']==sha(SRC/'all.ids')
        game=indexed(dest/'games.csv')
        assert len(game)==BLOCK*4 and not any(int(d['invalid']) for d in game.values())
    print('restricted vs direct',pair(indexed(home/ARMS[1]/'games.csv'),indexed(home/ARMS[2]/'games.csv')))
    print('later checkpoint vs earlier',pair(indexed(home/ARMS[0]/'games.csv'),indexed(home/ARMS[3]/'games.csv')))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--setup',action='store_true')
    p.add_argument('--digest')
    p.add_argument('--out',default='open-test')
    p.add_argument('--jobs',type=int,default=8)
    p.add_argument('--build',default='v65')
    a=p.parse_args()
    if a.setup:prepare()
    if a.digest:run(a)
    else:verify()
