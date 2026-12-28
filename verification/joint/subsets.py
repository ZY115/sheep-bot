"""Post-hoc inventory ablation. Keep carry's seat selection and compare a full-stock replay."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from joint_data import WORK, ROOT, paired, rows, sha
from arena import MANIFEST, CODES, M, U, S, inv, pointless, lifeline, repair, solver
from agent import Planner
from bridge import rank


def initialize():
    global shadow
    paired.initialize()
    shadow=Planner(SimpleNamespace(version='search',mode='carry',budget=240))


def play(job):
    row,mask=job
    stock0={name for name in (M,U,S) if CODES[name] in mask}
    deck=WORK/'check'/(row['case']+'.txt')
    assert sha(deck)==row['sha256']
    cards=[tuple(map(int,line.split())) for line in deck.read_text().splitlines()]
    b=paired.Board(cards,92702175301+int(row['sha256'][:14],16))
    calls=0
    log=Counter()
    with paired.Process() as child:
        solver.warm(child)
        while b.remaining():
            b.check()
            s,ids=b.observe()
            calls+=1
            assert calls<=len(cards)+24 and (ids or any(s.out))
            a=rank(repair(s,area=1),seconds=0,rollouts=paired.SIMS,threads=1,
                   most=12,seed=b.steps+1,session=child)
            b.mind=a.mind
            if b.used and (s.held>=0 or s.mixed):
                a,_=lifeline.protect(s,a)
            stock=stock0-set(b.used)
            available=stock.copy()
            if s.last<0:available.discard(U)
            a,why=inv.arrange(s,a,b.used,available)
            item=S if why=='early' else None
            pick=None
            if not a.options:
                assert len(s.bar)==6 and not any(t.lit and s.bar.count(t.kind)==2 for t in s.tiles)
                assert not any(n and s.bar.count(k)==2 for k,n in enumerate(s.out))
                if not available or pointless(s,b.used,available,allow_revive=False):break
                t=replace(s,moves=int(M in available),undos=int(U in available),shuffles=int(S in available))
                raw=solver.decide(t,seconds=0,rollouts=paired.SIMS,threads=1,
                                  most=12,seed=b.steps+1,session=child)
                assert not raw.options
                raw,_=inv.recommend(s,raw,available)
                item=paired.original(s,raw,b.used)
            elif not item:
                pick=a.line[0]
            ignored=shadow.choose(s,stock,a,item,pick,b.steps,log)
            assert ignored is None
            if item:
                assert item in available
                b.item(item)
            elif a.options:
                assert a.line
                for offset,tile in enumerate(a.line):
                    if tile>=len(ids):
                        assert offset
                        break
                    b.take(b.resolve(tile,ids))
            else:
                break
    b.check()
    assert set(b.used)<=stock0
    return dict(case=row['case'],group=row['group'],n=b.n,win=int(not b.remaining()),left=b.remaining(),
                steps=b.steps,requests=calls,roots=log['roots'],nodes=log['nodes'],
                path=hashlib.sha256(json.dumps(b.path).encode()).hexdigest(),
                order=''.join(CODES[k] for k in b.used))


def main():
    assert __debug__ and sys.platform=='win32' and sha(paired.EXE)==paired.MODEL
    assert sha(WORK/'search.dll')=='fc973e080bef67e562204fc009f7865b1b7e4d17a415a6b26a53187f255309ab'
    assert sha(WORK/'check/manifest.csv')==MANIFEST['check']
    paired.plan48.sources()
    ref=json.loads((WORK/'proxyA/meta.json').read_text())
    assert all(sha(ROOT/k)==v for k,v in ref['files'].items())
    ref['parent']=ref['head']
    ref['head']=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    ref['files']['verification/joint/subsets.py']=sha(Path(__file__))
    ref['supplementary']=True
    manifest=rows(WORK/'check')
    assert len(manifest)==1600
    with ProcessPoolExecutor(16,initializer=initialize) as pool:
        for mask in ('MUS','M','MS','MU','US','S','U'):
            name='stock'+mask
            ref['args'].update(name=name,stock=mask)
            dest=WORK/name
            dest.mkdir()
            (dest/'meta.json').write_text(json.dumps(ref,indent=2,sort_keys=True)+'\n',newline='\n')
            wins=0
            with (dest/'games.csv').open('x',newline='') as f:
                for n,r in enumerate(pool.map(play,((row,mask) for row in manifest)),1):
                    if n==1:
                        w=csv.DictWriter(f,fieldnames=list(r),lineterminator='\n')
                        w.writeheader()
                    w.writerow(r)
                    wins+=r['win']
                    if n%160==0:f.flush()
            assert n==1600 and all(sha(ROOT/k)==v for k,v in ref['files'].items())
            if mask=='MUS':
                def records(prefix):
                    return csv.DictReader((WORK/prefix/'games.csv').read_text().splitlines())
                for x,y in zip(records(name),records('proxyA'),strict=True):
                    assert all(y[k]==v for k,v in x.items()),(x,y)
                print('full-stock control replicated all 1600 paths and counters',flush=True)
            print(name,wins,len(manifest),sha(dest/'games.csv'),flush=True)


if __name__=='__main__':
    main()
