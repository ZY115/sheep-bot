"""Compare two verified search handoffs on the anonymous 234-card fixture.

Re-run both players with separate, permuted private arrays. A referee can
test exact failure bounds after the two players have committed their lines.
Only derived counts, hashes and anonymous click numbers are for export.
"""
from collections import Counter
from pathlib import Path
import argparse
import csv
import json
import hashlib
from recorded_check import Session, solver, parameters, play, sha, start_at, historical_actions, audit, check_path
from record import write, rows, BASE


def load(files,exe):
    db={}
    for name in files:
        path=BASE/(name+'.csv')
        meta=json.loads(path.with_suffix('.json').read_text())
        assert sha(path)==meta['csv'] and meta['permuted'] and sha(exe)==meta['exe']
        for arm,e in meta['params'].items():
            assert parameters(arm)==e['cfg']
            for k,h in e['checksums'].items():assert sha(Path(e['cfg'][k]))==h
        for r in rows(path):
            if r['offset']!='156' or r['threshold']!='0.4':continue
            arm=r['arm'];seed=int(r['seed'])
            assert seed not in db.setdefault(arm,{})
            db[arm][seed]=r
    return db


def replay(exe,r,serial):
    actions=[]
    with Session(exe,solver.NET,parameters(r['arm'])) as s:
        result=play(s,156,.4,int(r['seed']),int(r['most']),permute=serial,actions=actions)
        assert all(str(v)==r[k] for k,v in result.items())
        assert len(actions)==result['steps']-156
    return actions


def collect(a):
    db=load(a.files,a.exe)
    old,new=db[a.old],db[a.new]
    assert old.keys()==new.keys()
    a.out.mkdir(exist_ok=False)
    chosen=[]
    prefix=historical_actions(.4)
    for seed,r in sorted(old.items()):
        c=new[seed]
        if c['win']==r['win']:continue
        j=len(chosen)
        win,loss=(c,r) if int(c['win']) else (r,c)
        assert win['win']=='1' and loss['win']=='0'
        good=replay(a.exe,win,115132+j)
        bad=replay(a.exe,loss,375351+j)
        # The private array used to check each sequence is independent.
        game,_=start_at(0,.4,permute=761513+j)
        deck=[(x,y,-z,t) for _,x,y,t,z in game.left]
        index={c[0]:i for i,c in enumerate(game.left)}
        assert len(deck)==len(index)==234
        for seq,status in ((bad,False),(good,True)):
            check_path(deck,[index[q[3]] for q in prefix+seq],status)
        n=next(k for k,(x,y) in enumerate(zip(bad,good)) if x[3]!=y[3])
        # Validate the two candidate actions on the same public frame.
        inspect,_=start_at(156,.4)
        for q in bad[:n]:
            ident=q[3]
            x,y,_,kind=deck[index[ident]]
            assert inspect.take(solver.Tile(x,y,1000,kind,0))==ident
        view=inspect.observe()
        # Previous click histories are not collapsed in the replay.
        # This digest compares the current board and tray only.
        frame=(sorted((t.x,t.y,t.z,t.kind,t.pile,t.lit) for t in view.tiles),
               sorted(view.bar),sorted(view.fog),view.kinds)
        frame=hashlib.sha256(repr(frame).encode()).hexdigest()
        bar=Counter(view.bar)
        lit=Counter(t.kind for t in view.tiles if t.lit)
        def stats(q):
            x,y,_,t=deck[index[q[3]]]
            assert any(o.lit and (x,y,t)==(o.x,o.y,o.kind) for o in view.tiles)
            pile=next(o.pile for o in view.tiles if o.lit and (x,y,t)==(o.x,o.y,o.kind))
            return (bar[t],lit[t],int(bar[t]+lit[t]>=3),pile)
        b=stats(bad[n]);w=stats(good[n])
        chosen.append(dict(case=j,seed=seed,winner=win['arm'],loser=loss['arm'],
                           board=frame,bad_pile=b[3],good_pile=w[3],common=156+n,diverged=157+n,slot=len(view.bar),
                           hits=sum(bar[t]==2 for t in lit),groups=sum((bar[t]+lit[t])//3 for t in lit),
                           bad_plan=bad[n][0],good_plan=good[n][0],
                           bad_bar=b[0],bad_bright=b[1],bad_ready=b[2],
                           good_bar=w[0],good_bright=w[1],good_ready=w[2],
                           steps=loss['steps'],loss_path=loss['path'],win_path=win['path']))
        d=a.out
        (d/f'{j}.txt').write_text(''.join('%d %d %d %d\n'%t for t in deck))
        with (d/f'{j}.taps.csv').open('w',newline='') as f:
            table=csv.writer(f)
            table.writerow(['case','after','step','tile','judge'])
            table.writerows((j,k,m,l,index[i]) for k,m,l,i in prefix+bad)
        print(j,seed,157+n,len(view.bar),win['arm'],flush=True)
    assert chosen
    write(a.out/'contrasts.csv',chosen)
    (a.out/'ids').write_text(''.join(f'{i}\n' for i in range(len(chosen))))
    return chosen


def analyze(a,chosen):
    audit(a.judge,a.out,a.jobs)
    results=[]
    for r in rows(a.out/'diagnostic/cases.csv'):
        d=chosen[int(r['case'])]
        lo,hi=int(r['lo']),int(r['hi'])
        # A new route through the last common observation is a complete
        # constructive proof for all its predecessors, up to that point.
        lo=max(d['common'],lo)
        assert lo<hi<=int(d['steps'])
        results.append(dict(**d,live=lo,dead=hi,resolved=int(hi==lo+1),delay=hi-d['diverged']))
    assert len(results)==len(chosen)
    write(a.out/'paths.csv',results)
    print('first disagreement',Counter(r['diverged'] for r in results),
          'slot',Counter(r['slot'] for r in results),'delay',Counter(r['delay'] for r in results))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('exe',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('old')
    p.add_argument('new')
    p.add_argument('files',nargs='+')
    p.add_argument('--judge',type=Path,default=BASE/'judge52.exe')
    p.add_argument('--jobs',type=int,default=1)
    args=p.parse_args()
    analyze(args,collect(args))
