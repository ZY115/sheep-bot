"""Fresh stress deals with weak to absent spatial correlations.

There are twice as many 15-type deals as varying-type deals. Report them
separately. Never pool these games into the ten-group confirmation set.
"""
import argparse
from collections import Counter
from screening import ROOT,EXE,BASE,make_set,indexed,sha
from rounds import compare

DATA='unstructured'
N=8192
SEED=2051127943
REF='rough1/slack6500u50z0'
C=BASE/DATA
DIGEST='5be37b3c0163af9ec45ed029d8374af1ab599065088d68fe253e53fd21678ba4'


def verify():
    d=indexed(C/'manifest.csv')
    assert Counter(v['group'] for v in d.values())=={'random':2*N,'otherrandom':N}
    assert {int(r['seed']) for r in d.values()}==set(range(SEED,SEED+3*N))
    assert list(map(int,(C/'all.ids').read_text().split()))==list(range(3*N))
    cases={r['sha256'] for r in d.values()}
    assert len(cases)==3*N
    for tag in ('dev','pilot','hold','lock','inspect','screen16'):
        for row in indexed(BASE/tag/'manifest.csv').values():
            assert row['sha256'] not in cases and int(row['seed']) not in range(SEED,SEED+3*N)
    print('manifest',sha(C/'manifest.csv'),'cases',sha(C/'all.ids'),flush=True)


def setup():
    assert not C.exists()
    assert sha(EXE)=='aad501d230e5aa66fed7540de92a73082fe1c4b31a0371a0cc4f66ed7c24aba0'
    make_set(C,ROOT,SEED,N,['random','random','otherrandom'],EXE)
    (C/'all.ids').write_text(''.join(f'{i}\n' for i in range(3*N)))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('arms',nargs='*')
    p.add_argument('--setup',action='store_true')
    p.add_argument('--out',default='rough1')
    p.add_argument('--build',default='v56')
    p.add_argument('--jobs',type=int,default=8)
    a=p.parse_args()
    if a.setup:setup()
    verify()
    assert sha(C/'manifest.csv')==DIGEST
    for key in a.arms:
        ref=None if a.out+'/'+key==REF else REF
        compare(a.out,DATA,a.build,[key],a.jobs,ref)
