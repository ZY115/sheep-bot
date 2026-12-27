"""Check a reconstructed full game with a second rule implementation.

Uses the anonymous public fixture only. Each candidate first commits to a
sequence in a fresh session. Never pass the judge's order, hidden faces,
alternative labels or complete-graph edges to the decision process.
"""
from pathlib import Path
import argparse
import csv
import json
import subprocess
from diagnose import check_path
from reconstructed import start_at, play, parameters, Session, solver, sha


def historical_actions(threshold):
    """Reconstruct option numbers on the public 156-click prefix."""
    game,v=start_at(0,threshold)
    result=[]
    for k in range(156):
        ident,x,y,kind,_=game.left[0]
        assert ident==k+1
        visible=[j for j,t in enumerate(v.tiles)
                 if t.lit and (t.x,t.y,t.kind)==(x,y,kind)]
        assert len(visible)==1
        option=visible[0]
        assert game.take(v.tiles[option])==ident
        result.append((k,k+1,option,ident))
        v=game.observe()
    return result


def collect(exe, path, dest, kind):
    entries=list(csv.DictReader(path.open()))
    metadata=json.loads(path.with_suffix('.json').read_text())
    assert metadata['exe']==sha(exe) and metadata['csv']==sha(path)
    assert all(int(r['offset']) in (0,156) for r in entries)
    unique={}
    for r in entries:
        if kind=='wins' and not int(r['win']):continue
        unique.setdefault((r['arm'],r['offset'],r['path']),r)
    assert unique
    dest.mkdir(exist_ok=False)
    pending=[]
    history={}
    index=[]
    for j,r in enumerate(unique.values()):
        cfg=parameters(r['arm'])
        assert cfg==metadata['params'][r['arm']]['cfg']
        for k,h in metadata['params'][r['arm']]['checksums'].items():
            assert sha(Path(cfg[k]))==h
        offset=int(r['offset'])
        actions=[]
        with Session(exe,solver.NET,cfg) as s:
            result=play(s,offset,float(r['threshold']),int(r['seed']),int(r['most']),
                        permute=782711+j,actions=actions)
        assert all(str(v)==r[k] for k,v in result.items())
        # Only the judge sees this newly shuffled mapping.
        game,_=start_at(0,.4,permute=632713+j)
        deck=[(x,y,-z,t) for _,x,y,t,z in game.left]
        idx={c[0]:i for i,c in enumerate(game.left)}
        # The supplied corrected puzzle includes actual taps 1..156.
        # They belong to the judge's full trace, never to the player's
        # suffix digest. Rebuild their indices without the judge's order.
        if offset:
            threshold=float(r['threshold'])
            if threshold not in history:history[threshold]=historical_actions(threshold)
            actions=history[threshold]+actions
        taps=[idx[t[3]] for t in actions]
        check_path(deck,taps,result['win'])
        assert len(taps)==result['steps'] and len(set(taps))==len(taps)
        index.append(dict(case=j,arm=r['arm'],offset=offset,seed=r['seed'],path=r['path'],
                          steps=result['steps'],win=result['win']))
        if not result['win']:
            pending.append(j)
            (dest/f'{j}.txt').write_text(''.join('%d %d %d %d\n'%t for t in deck))
            with (dest/f'{j}.taps.csv').open('w',newline='') as f:
                w=csv.writer(f)
                w.writerow(['case','after','step','tile','judge'])
                w.writerows((j,a,b,c,idx[d]) for a,b,c,d in actions)
    with (dest/'checked.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(index[0]))
        w.writeheader()
        w.writerows(index)
    (dest/'ids').write_text(''.join(f'{i}\n' for i in pending))
    print(len(index),'distinct policies and paths verified',
          sum(r['win'] for r in index),'complete wins',flush=True)
    return pending


def audit(exe,folder,jobs):
    subprocess.run([exe,folder,folder/'ids',folder,folder/'diagnostic',str(jobs),
                    '100000','0','32'],check=True)
    for r in csv.DictReader((folder/'diagnostic/cases.csv').open()):
        j=r['case']
        deck=[tuple(map(int,l.split())) for l in (folder/f'{j}.txt').read_text().splitlines()]
        taps=[int(x['judge']) for x in csv.DictReader((folder/f'{j}.taps.csv').open())]
        lo=int(r['lo'])
        if lo>=0:
            solution=list(map(int,(folder/f'diagnostic/{j}.witness').read_text().split()))
            assert solution[:lo]==taps[:lo]
            check_path(deck,solution,True)
        print(j,'last proven live',lo,'first proven lost',r['hi'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('exe',type=Path)
    p.add_argument('csv',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--judge',type=Path)
    p.add_argument('--jobs',type=int,default=2)
    p.add_argument('--kind',choices=['all','wins'],default='all')
    a=p.parse_args()
    failed=collect(a.exe,a.csv,a.out,a.kind)
    if failed and a.judge:audit(a.judge,a.out,a.jobs)
