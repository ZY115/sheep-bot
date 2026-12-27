"""Visibility audit independent of solver paths and of the historical puzzle.

We create synthetic scenes along random legal uncovered-tile removal
orders, without imposing a tray. Only the recognizer and the geometry
repair run, so these are not attempts or score measurements.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import argparse
import csv
import random
from device import BASE, sha, indexed, Timeline, fakegame, replace, windows_fonts, os, cv2
from pathlib import Path
from vision import Eye
from visibility import fixed,overlap


def edges(frame,actual):
    expected=set()
    observed=set()
    for i,(x,y,z,k,p,b) in enumerate(frame):
        if b or (x,y) not in actual:continue
        for j,(u,v,h,t,d,r) in enumerate(frame):
            if r or j==i or (u,v) not in actual or not overlap(x,y,u,v):continue
            if actual[x,y]>actual[u,v]:expected.add((i,j))
            if z>h:observed.add((i,j))
    return expected,observed


def differences(frame,actual,**opts):
    expected,prior=edges(frame,actual)
    corrected=fixed(frame,**opts)
    _,later=edges(corrected,actual)
    return dict(relations=len(expected),errors=len(expected-prior),changed=int(frame!=corrected),
                gained=len((expected-prior)&later),lost=len((expected&prior)-later),
                remaining=len(expected-later))


def init():
    if os.name=='nt':windows_fonts()
    cv2.setNumThreads(1)


def render(job,record=None):
    game,metadata,src,stride=job
    rng=random.Random(726489787+game)
    source=src/f'{game}.txt'
    assert sha(source)==metadata['sha256']
    deck=[tuple(map(int,r.split())) for r in source.read_text().splitlines()]
    look=replace(fakegame.REAL,width=780,height=1712,unit=11.226,left=30.8,
                 top=355.7,bar_top=1387.,bar_gap=8.035)
    assert all(0<=look.left+look.unit*x<=look.width-look.unit*8 and
               0<=look.top+look.unit*y<=look.bar_top-look.unit*9 for x,y,z,t in deck)
    phone=Timeline(deck,look,seed=game)
    phone.sleep(2.)
    eye=Eye()
    parents=[{j for j,(u,v,h,t) in enumerate(deck) if z<h and overlap(x,y,u,v)}
             for x,y,z,k in deck]
    remaining=set(range(len(deck)))
    outcomes=[]
    for step in range(len(deck)):
        lit=sorted(i for i in remaining if not parents[i]&remaining)
        if step%stride==0 and len(remaining)>=24:
            pic=phone.capture()
            frame=eye.look(pic)
            dims,piles=eye.below(pic,frame)
            rows=[(*eye.cell(f),1000,f.kind,piles.get(eye.cell(f),0),1) for f in frame.faces]
            rows.extend((d.col,d.row,900-d.depth,d.kind,0,0) for d in dims)
            # The audit alone maps recognition grid origin to rendering
            # origin. It cannot affect the translated-invariant repair.
            offsets=Counter()
            for f in frame.faces:
                x,y=eye.cell(f)
                dx=round((f.x-look.left-eye.grid.margin)/look.unit)
                dy=round((f.y-look.top-eye.grid.margin)/look.unit)
                offsets[dx-x,dy-y]+=1
            if offsets:
                (dx,dy),confidence=offsets.most_common(1)[0]
            else:
                dx=dy=confidence=0
            actual={}
            for i in remaining:
                x,y,z,_=deck[i]
                actual[x-dx,y-dy]=max(actual.get((x-dx,y-dy),-10000),z)
            symbols={(x,y)for x,y,z,k,p,b in rows if b}
            reference={(deck[i][0]-dx,deck[i][1]-dy)for i in lit}
            if record is not None:
                # Diagnostic sink for generated scenes only. No pixels or
                # undisclosed faces leave this process.
                record(step,rows,[(d.kind,d.seen)for d in dims],
                       [actual.get((x,y)) for x,y,z,k,p,b in rows])
            metrics=differences(rows,actual,area=1)
            assert metrics['errors']+metrics['lost']==metrics['remaining']+metrics['gained']
            outcomes.append(dict(case=game,group=metadata['group'],after=step,free=len(lit),seen=len(frame.faces),
                            bright_matches=len(reference&symbols),origin_agreement=confidence,
                            dim=len(dims),mapped=sum((d.col,d.row)in actual for d in dims),**metrics))
        picked=rng.choice(lit)
        phone.tiles[picked]['where']='gone'
        remaining.remove(picked)
    return outcomes


def study(a):
    src=BASE/a.set
    data=indexed(src/'manifest.csv')
    ids=sorted(data)[:a.games]
    total=Counter()
    with a.csv.open('x',newline='',encoding='utf8') as f:
        with ProcessPoolExecutor(a.jobs,initializer=init)as pool:
            groups=pool.map(render,[(j,data[j],src,a.stride)for j in ids])
            writer=None
            for n,items in enumerate(groups):
                if writer is None:
                    writer=csv.DictWriter(f,list(items[0]))
                    writer.writeheader()
                writer.writerows(items)
                f.flush()
                for row in items:
                    total.update({k:v for k,v in row.items() if k not in ('group','case','after')})
                    total['frames']+=1
                if (n+1)%20==0 or n+1==len(ids):print(n+1,dict(total),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('csv',type=Path)
    p.add_argument('--set',choices=('dev','pilot'),default='dev')
    p.add_argument('--jobs',type=int,default=2)
    p.add_argument('--games',type=int,default=320)
    p.add_argument('--stride',type=int,default=20)
    study(p.parse_args())
