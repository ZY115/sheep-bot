"""Paired Windows-only experiment. The judge never passes deck IDs or hidden labels."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'verification/study')]
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import csv
import hashlib
import json
import os
import subprocess
from collections import Counter
import solver
import plan48
import lifeline
from table import Board
from prefix import Pipe
from visibility import repair

BASE = ROOT/'out/items'
EXE = ROOT/'out/study/route82/observe.exe'
MODEL = '79d58650334ba88584083f848aba8afdf578d3118a3fabf7f72b49e4737aa444'
SETS = {'trial':'aee7b5c086ab19cd7a547a9296e4ff6a7aa4b1d4f74638ffb23e4c104f48fb75',
        'fresh':'1b20431a949f7976d4fce99f3b20a14ff53068ccf4f455b68bb8f924e43f9d77'}
SIMS = 240


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Process(Pipe):
    def __init__(self):
        self.child = subprocess.Popen([str(EXE),str(solver.NET),'--session'],
                                      stdin=subprocess.PIPE,stdout=subprocess.PIPE,env=ENV)


def initialize():
    global ENV
    ENV=plan48.environment(plan48.parameters())


def original(s, a, used):
    value={'撤回':a.undo,'移出':a.move_out,'洗牌':a.shuffle}
    last='移出' in used
    def score(k):
        return (-value[k]*(.7 if k=='移出' and last else 1),last and k=='移出')
    return min((k for k in value if value[k]>=0),key=score,default=None)


def run_one(args):
    case,group,deck,expected,arm,revival = args
    if arm!='base':
        from plan48 import inventory as inv
    assert sha(deck) == expected
    cards=[tuple(map(int,x.split())) for x in deck.read_text().splitlines()]
    b=Board(cards, 92702175301+int(expected[:14],16))
    moved,undo,shuffle,revive=-1,-1,-1,-1
    first=-1
    previous=None
    dry=[]
    def measure():
        if previous and previous[1]==sum(b.cleared.values()):
            dry.append(previous[0])
    decision=0
    reasons=Counter()
    with Process() as child:
        solver.warm(child)
        while b.remaining():
            b.check()
            assert b.steps <= len(cards)+10
            s,ids=b.observe()
            if not ids and not any(s.out):
                raise ValueError('unresolved tray')
            decision+=1
            assert decision<=len(cards)+24
            a=solver.decide(repair(s,area=1),seconds=0,rollouts=SIMS,threads=1,
                            most=12,seed=b.steps+1,session=child)
            b.mind=a.mind
            if b.used:
                a,_=lifeline.protect(s,a)
            available={'移出','撤回','洗牌'}-set(b.used)
            if s.last<0:
                available.discard('撤回')
            early='洗牌' in available and lifeline.after_undo(s,b.used)
            if arm!='base':
                a,why=inv.arrange(s,a,b.used,available)
                early=why=='early'
                if why and not early:
                    reasons[why]+=1
            if a.options and not early:
                # A solved sequence may permute its first few taps relative to
                # the reported best option. Follow the executable line as on Mac.
                assert a.line
                for offset,pick in enumerate(a.line):
                    if pick >= len(ids):
                        assert offset
                        break  # Ask again when a dim tile becomes bright.
                    i=b.resolve(pick,ids)
                    b.take(i)
                continue
            if early:
                item='洗牌'
                reasons['early']+=1
            else:
                assert len(s.bar)==6
                assert not any(t.lit and s.bar.count(t.kind)==2 for t in s.tiles)
                assert not any(n and s.bar.count(k)==2 for k,n in enumerate(s.out))
                if first<0:
                    first=b.steps
                if not available and revival and '复活' not in b.used:
                    available={'复活'}
                if not available:
                    break
                t=replace(s,moves=int(bool(available & {'复活','移出'})),shuffles=int('洗牌' in available),
                          undos=int('撤回' in available))
                raw=solver.decide(t,seconds=0,rollouts=SIMS,threads=1,most=12,seed=b.steps+1,session=child)
                assert not raw.options
                if arm!='base':
                    raw,why=inv.recommend(s,raw,available)
                    if why:
                        reasons[why]+=1
                item=original(s,raw,b.used)
                if '复活' in available:
                    tile=raw.after
                    if -len(s.out)<=tile<0 and s.out[-tile-1]:
                        board=[j for j,t in enumerate(s.tiles) if t.lit and t.x<1000]
                        def support(j):
                            bar=solver.push(s.bar,s.tiles[j].kind)
                            free=bar[:3]+[s.tiles[k].kind for k in board if j!=k]
                            bar=bar[3:]
                            pairs={k for k in bar if bar.count(k)==2}
                            return (len(pairs&set(free)),len(pairs),len(set(bar)&set(free)))
                        tile=max(board,key=support,default=99999)
                    if not 0<=tile<len(ids) or s.tiles[tile].x>=1000:
                        break
                    b.take(b.resolve(tile,ids),seventh=True)
                    item='复活'
                if not item:
                    break
            assert item in available
            if item=='移出':moved=b.steps
            if item=='撤回':undo=b.steps
            if item=='洗牌':shuffle=b.steps
            if item=='复活':revive=b.steps
            measure()
            previous=(item,sum(b.cleared.values()))
            b.item(item)
    measure()
    b.check()
    return dict(case=case,group=group,n=b.n,win=int(b.remaining()==0),left=b.remaining(),steps=b.steps,
                first=first,move=moved,undo=undo,shuffle=shuffle,revive=revive,requests=decision,
                items=len(b.used),order=''.join({'移出':'M','撤回':'U','洗牌':'S','复活':'R'}[k] for k in b.used),
                immediate=int(undo>=0 and shuffle>=0 and b.used.index('撤回')<b.used.index('洗牌')
                              and 0<=shuffle-undo<=1),early=reasons['early'],
                dry=''.join({'移出':'M','撤回':'U','洗牌':'S','复活':'R'}[k] for k in dry),
                revised=sum(reasons.values())-reasons['early'],
                path=hashlib.sha256(json.dumps(b.path).encode()).hexdigest())


def main():
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('dataset',choices=SETS)
    p.add_argument('arm',choices=('base','plan'))
    p.add_argument('--count',type=int)
    p.add_argument('--jobs',type=int,default=16)
    p.add_argument('--revival',action='store_true')
    a=p.parse_args()
    assert sys.platform=='win32' and __debug__ and 1<=a.jobs<=16
    assert a.name.isalnum() and sha(EXE)==MODEL
    plan48.sources()
    data=BASE/a.dataset
    assert sha(data/'manifest.csv')==SETS[a.dataset]
    rows=list(csv.DictReader((data/'manifest.csv').read_text().splitlines()))
    if a.count:
        assert a.dataset=='trial'
        rows=rows[:a.count]
    initialize()
    dest=BASE/a.name
    dest.mkdir()
    src=[Path(__file__), HERE/'table.py', ROOT/'lifeline.py',ROOT/'plan48/__init__.py',
         ROOT/'solver/__init__.py',ROOT/'verification/study/visibility.py',ROOT/'verification/study/prefix.py']
    src.extend([ROOT/'solver/net.bin', HERE/'prepare.py'])
    if a.arm!='base':src.append(ROOT/'plan48/inventory.py')
    meta=dict(config=vars(a),source={str(p.relative_to(ROOT).as_posix()):sha(p) for p in src},
              head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
              python=sys.version.split()[0],sims=SIMS,threads=1,millis=0,policy=plan48.LOCK,
              backend=MODEL,manifest=SETS[a.dataset],compiler='Zig 0.15.2',
              flags=json.loads(EXE.with_suffix('.json').read_text())['command'])
    (dest/'build.json').write_text(json.dumps(meta,indent=2,sort_keys=True)+'\n',encoding='utf8')
    jobs=[(int(r['case']),r['group'],data/(r['case']+'.txt'),r['sha256'],a.arm,a.revival) for r in rows]
    with ProcessPoolExecutor(a.jobs,initializer=initialize) as pool, (dest/'games.csv').open('x',newline='') as out:
        wins=0
        for i,r in enumerate(pool.map(run_one,jobs),1):
            if i==1:
                w=csv.DictWriter(out,fieldnames=list(r))
                w.writeheader()
            w.writerow(r)
            wins+=r['win']
            if i%40==0 or i==len(rows):
                out.flush()
                print(i,'/',len(rows),flush=True)
    assert all(sha(ROOT/k)==v for k,v in meta['source'].items())
    print(a.name,'wins',wins,'/',len(rows),'verified',sha(dest/'games.csv'))


if __name__=='__main__':
    main()
