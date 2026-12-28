"""Same judge, same paired seeds. Policies get the public view and available items only."""
import argparse
from pathlib import Path
import csv
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import hashlib
import json
import subprocess
import sys

from joint_data import WORK, ROOT, HERE, paired, rows, sha
from plan48 import inventory as inv
from plan48.terminal import pointless
import solver
import lifeline
from visibility import repair

MANIFEST={
 'dev':'9114ebd0509e39b6800a5ab7ecb73bfa5b40dec97746c280b1a565e4c5714045',
 'check':'3c6b5f8472790baaecb3627dea380563b462d8d668671c0d64e8638a1ab9105d',
}
M,U,S,R='移出','撤回','洗牌','复活'
CODES={M:'M',U:'U',S:'S',R:'R'}


def initialize(cfg):
    global planner,config
    paired.initialize()
    config=cfg
    from agent import Planner
    planner=Planner(cfg)


def episode(row):
    case=int(row['case'])
    folder=WORK/config.dataset
    deck=folder/(str(case)+'.txt')
    expected=row['sha256']
    assert sha(deck)==expected
    cards=[tuple(map(int,line.split())) for line in deck.read_text().splitlines()]
    b=paired.Board(cards,92702175301+int(expected[:14],16))
    log=Counter()
    decision=0
    first=-1
    prev=None
    dry=[]
    events=[]
    def measure():
        if prev and prev[1]==sum(b.cleared.values()):
            dry.append(CODES[prev[0]])
    with paired.Process() as child:
        solver.warm(child)
        while b.remaining():
            b.check()
            s,ids=b.observe()
            decision+=1
            assert decision<=len(cards)+24 and (ids or any(s.out))
            policy=solver.decide
            if config.mode!='old':
                from bridge import rank
                policy=rank
            a=policy(repair(s,area=1),seconds=0,rollouts=paired.SIMS,threads=1,
                            most=12,seed=b.steps+1,session=child)
            b.mind=a.mind
            if b.used and (config.mode=='old' or s.held>=0 or s.mixed):
                a,_=lifeline.protect(s,a)
            stock=set((M,U,S))-set(b.used)
            if config.revival and R not in b.used:stock.add(R)
            available=stock-{R}
            if s.last<0:available.discard(U)
            a,why=inv.arrange(s,a,b.used,available)
            pick=None
            item=S if why=='early' else None
            if not a.options:
                assert len(s.bar)==6 and not any(t.lit and s.bar.count(t.kind)==2 for t in s.tiles)
                assert not any(n and s.bar.count(t)==2 for t,n in enumerate(s.out))
                if first<0:first=b.steps
                if not available and R in stock:available={R}
                if not available or pointless(s,b.used,available,allow_revive=config.revival):break
                t=replace(s,moves=int(bool(available&{R,M})),undos=int(U in available),shuffles=int(S in available))
                raw=solver.decide(t,seconds=0,rollouts=paired.SIMS,threads=1,most=12,seed=b.steps+1,session=child)
                assert not raw.options
                raw,_=inv.recommend(s,raw,available)
                item=paired.original(s,raw,b.used)
                if R in available:
                    item=R
                    pick=raw.after
                    if -len(s.out)<=pick<0 and s.out[-pick-1]:
                        board=[j for j,t in enumerate(s.tiles) if t.lit and t.x<1000]
                        def support(j):
                            bar=solver.push(s.bar,s.tiles[j].kind)
                            free=bar[:3]+[s.tiles[k].kind for k in board if j!=k]
                            bar=bar[3:]
                            pairs={k for k in bar if bar.count(k)==2}
                            return (len(pairs&set(free)),len(pairs),len(set(bar)&set(free)))
                        pick=max(board,key=support,default=99999)
            elif not item:
                pick=a.line[0]
            line=a.line
            changed=planner.choose(s,stock,a,item,pick,b.steps,log)
            if changed:
                nxt,tile=changed
                events.append((b.steps,len(s.bar),CODES.get(item,'P'),CODES.get(nxt,'P')))
                item,pick=nxt,tile
                if not item:line=[pick]
            if not item:
                if not a.options:break
                assert line
                for offset,tile in enumerate(line):
                    if tile>=len(ids):
                        assert offset
                        break
                    b.take(b.resolve(tile,ids))
                continue
            assert item in available
            if item==R:
                if not 0<=pick<len(ids) or s.tiles[pick].x>=1000:break
                b.take(b.resolve(pick,ids),seventh=True)
            if item==S and len(s.bar)<6:log['early']+=1
            measure()
            prev=(item,sum(b.cleared.values()))
            b.item(item)
    measure()
    b.check()
    return dict(case=case,group=row['group'],n=b.n,win=int(b.remaining()==0),left=b.remaining(),
                first=first,steps=b.steps,requests=decision,order=''.join(CODES[k] for k in b.used),
                dry=''.join(dry),early=log['early'],changed=len(events),
                edits=' '.join(f'{d}.{n}.{x}{y}' for d,n,x,y in events),
                roots=log['roots'],both=log['both'],nodes=log['nodes'],deep=log['deep'],
                path=hashlib.sha256(json.dumps(b.path).encode()).hexdigest())


def main():
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('dataset',choices=MANIFEST)
    p.add_argument('mode',choices=['old','carry','joint','late','broad'])
    p.add_argument('--revival',action='store_true')
    p.add_argument('--count',type=int)
    p.add_argument('--budget',type=int,default=240)
    p.add_argument('--version',default='search')
    args=p.parse_args()
    assert sys.platform=='win32' and __debug__ and args.name.isalnum() and args.version.isalnum()
    assert sha(paired.EXE)==paired.MODEL and sha(WORK/args.dataset/'manifest.csv')==MANIFEST[args.dataset]
    assert not args.count or args.dataset=='dev'
    if args.dataset=='check':
        assert args.mode in ('old','carry','broad') and args.budget==240
    paired.plan48.sources()
    src=[Path(__file__),HERE/'joint_data.py',ROOT/'plan48/inventory.py',ROOT/'plan48/terminal.py',
         ROOT/'verification/items/paired.py',ROOT/'verification/items/table.py',ROOT/'solver/net.bin',
         ROOT/'solver/__init__.py',ROOT/'lifeline.py',ROOT/'verification/study/visibility.py']
    src.extend([HERE/'bridge.py',HERE/'agent.py',HERE/'tree.cpp',HERE/'frontier.hpp',
                WORK/(args.version+'.dll'),WORK/'critic/value.bin'])
    assert sha(WORK/(args.version+'.dll'))=='fc973e080bef67e562204fc009f7865b1b7e4d17a415a6b26a53187f255309ab'
    meta=dict(args=vars(args),head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
              files={path.relative_to(ROOT).as_posix():sha(path) for path in src},manifest=MANIFEST[args.dataset],
              python=sys.version.split()[0],backend=paired.MODEL,policy=paired.plan48.LOCK,rollouts=paired.SIMS,
              threads=1,jobs=16,millis=0,compiler='Zig 0.15.2',
              flags=json.loads(paired.EXE.with_suffix('.json').read_text())['command'])
    dest=WORK/args.name
    dest.mkdir()
    (dest/'meta.json').write_text(json.dumps(meta,indent=2,sort_keys=True)+'\n',newline='\n')
    jobs=rows(WORK/args.dataset)[:args.count]
    with ProcessPoolExecutor(16,initializer=initialize,initargs=(args,)) as pool, \
            (dest/'games.csv').open('x',newline='') as f:
        wins=0
        for i,r in enumerate(pool.map(episode,jobs),1):
            if i==1:
                writer=csv.DictWriter(f,fieldnames=list(r),lineterminator='\n')
                writer.writeheader()
            writer.writerow(r)
            wins+=r['win']
            if i%80==0:
                f.flush()
                print(i,len(jobs),flush=True)
    assert all(sha(ROOT/k)==v for k,v in meta['files'].items())
    print(args.name,wins,len(jobs),sha(dest/'games.csv'))


if __name__=='__main__':
    main()
