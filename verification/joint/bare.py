"""Supplementary paired control requested after the three inventory policies were locked.

Launch the archived Plan48 with all items set to zero. In particular do not
run inventory.arrange(), the reserve adapter or any item-dependent ordering.
"""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from types import SimpleNamespace
from pathlib import Path
import csv
import json
import hashlib
import subprocess
import sys
from joint_data import WORK, ROOT, paired, rows, sha
from arena import MANIFEST
from agent import Planner
from visibility import repair
import solver


def initialize():
    global shadow
    paired.initialize()
    shadow=Planner(SimpleNamespace(version='search',mode='old',budget=240))


def play(row):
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
            assert not b.used and not any((s.moves,s.shuffles,s.undos)) and not any(s.out)
            calls+=1
            assert calls<=len(cards)+1
            a=solver.decide(repair(s,area=1),seconds=0,rollouts=paired.SIMS,threads=1,
                            most=12,seed=b.steps+1,session=child)
            b.mind=a.mind
            if not a.options:
                assert len(s.bar)==6 and not any(t.lit and s.bar.count(t.kind)==2 for t in s.tiles)
                break
            assert a.line
            ignored=shadow.choose(s,set(),a,None,a.line[0],b.steps,log)
            assert ignored is None
            for offset,pick in enumerate(a.line):
                assert pick>=0
                if pick>=len(ids):
                    assert offset
                    break
                b.take(b.resolve(pick,ids))
    b.check()
    assert not b.used
    return dict(case=row['case'],group=row['group'],n=b.n,win=int(not b.remaining()),left=b.remaining(),
                steps=b.steps,requests=calls,roots=log['roots'],nodes=log['nodes'],
                path=hashlib.sha256(json.dumps(b.path).encode()).hexdigest())


def main():
    assert __debug__ and sys.platform=='win32' and sha(paired.EXE)==paired.MODEL
    assert sha(WORK/'search.dll')=='fc973e080bef67e562204fc009f7865b1b7e4d17a415a6b26a53187f255309ab'
    assert sha(WORK/'check/manifest.csv')==MANIFEST['check']
    paired.plan48.sources()
    ref=json.loads((WORK/'lastA/meta.json').read_text())
    assert all(sha(ROOT/k)==v for k,v in ref['files'].items())
    ref['args'].update(mode='bare',name='bare')
    ref['parent']=ref['head']
    ref['head']=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    ref['files']['verification/joint/bare.py']=sha(Path(__file__))
    ref['supplementary']=True
    dest=WORK/'bare'
    dest.mkdir()
    (dest/'meta.json').write_text(json.dumps(ref,indent=2,sort_keys=True)+'\n',newline='\n')
    wins=0
    with ProcessPoolExecutor(16,initializer=initialize) as pool,(dest/'games.csv').open('x',newline='') as f:
        for n,r in enumerate(pool.map(play,rows(WORK/'check')),1):
            if n==1:
                w=csv.DictWriter(f,fieldnames=list(r),lineterminator='\n')
                w.writeheader()
            w.writerow(r)
            wins+=r['win']
            if n%160==0:
                f.flush()
                print(n,flush=True)
    assert n==1600 and all(sha(ROOT/k)==v for k,v in ref['files'].items())
    print('no items',wins,'/',n,sha(dest/'games.csv'))


if __name__=='__main__':
    main()
