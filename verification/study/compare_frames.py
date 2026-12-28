"""Matched decisions on previously recorded PUBLIC synthetic pixel observations.

This benchmark does not infer win rates. Each request, including any memory
from the source policy, is held fixed across solver processes. It measures
the request/response path and audits the returned actions against the input.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import statistics
from hashlib import sha256
from decider import parameters
from device import Session, solver


def inspect(text,answer):
    head,*rows=text.splitlines()
    kinds,moves,shuffles,undos,hidden,rollouts,millis,threads,seed,guesses,most,mixed=map(int,head.split())
    assert not (moves or shuffles or undos or millis or mixed) and threads==1
    tray=Counter(map(int,rows[0].split()[2:]))
    n=int(rows[3].split()[1])
    tiles=[list(map(int,x.split())) for x in rows[4:4+n]]
    free=Counter(t[3] for t in tiles if t[5] and t[3]>=0)
    unknown=sum(t[3]<0 for t in tiles)
    after=answer.splitlines()
    options=[list(r.split()) for r in after if r and r[0].isdigit()]
    search=any(int(r[3])>0 for r in options)
    line=next((list(map(int,r.split()[1:])) for r in after if r.startswith('line ')),[])
    def has_exit(bar,avail):
        return any(avail[t]+bar[t]>=3 and bar.total()+3-bar[t]<=7 for t in avail)
    guaranteed=has_exit(tray,free)
    sacrificed=False
    unlit=seen=0
    for i,j in enumerate(line):
        if not 0<=j<len(tiles) or j in line[:i]:raise ValueError('duplicate or invalid card')
        t=tiles[j][3]
        if t<0:raise ValueError('unknown label')
        if not tiles[j][5]:
            unlit+=1
            if not i:raise ValueError('dim first card')
        else:
            seen+=1;free[t]-=1
        tray[t]+=1
        hit=tray[t]==3
        if hit:tray[t]=0
        if tray.total()>=7:raise ValueError('overflow')
        if not i:sacrificed=guaranteed and not hit and not has_exit(tray,free)
    if len(line)>most and most>0:raise ValueError('line too long')
    return dict(hidden=hidden,unknown=unknown,first=line[0] if line else -1,
                size=len(line),dim=unlit,search=int(search),available=int(guaranteed),
                spent=int(sacrificed),refused=int(not line and guaranteed))


def main(a):
    obs=[pair[0] for path in a.frames for pair in map(json.loads,path.read_text(encoding='utf8').splitlines())]
    digest=sha256(json.dumps(obs).encode()).hexdigest()
    evidence={}
    for key in a.arms:
        settings=parameters(key)
        if a.strict and settings:settings['STUDY_PARTIAL']='0'
        session=Session(a.exe,solver.NET,settings)
        trials=[]
        with session:
            solver.warm(session)
            session.durations.clear()
            first=None
            for _ in range(a.repeat):
                session.durations.clear()
                values=[inspect(x,session.request(x,15)) for x in obs]
                if first is not None:assert first==values
                first=values
                trials.append(session.durations.copy())
        ms=sorted(statistics.median(t) for t in zip(*trials))
        lookup={k:sum(v[k] for v in values) for k in ('search','size','dim','available','spent','refused')}
        result=dict(frames=len(obs),unknown_frames=sum(v['unknown']>0 for v in values),
                    **lookup,median_ms=round(statistics.median(ms),4),p95_ms=round(ms[math.ceil(.95*len(ms))-1],4),
                    total_ms=round(sum(ms),4),p99_ms=round(ms[math.ceil(.99*len(ms))-1],4))
        print(key,result,flush=True)
        evidence[key]=dict(summary=result,records=values,latencies_ms=trials)
    with a.out.open('x') as f:
        json.dump(dict(source=digest,exe=sha256(a.exe.read_bytes()).hexdigest(),
                       strict=a.strict,tests=evidence),f)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('exe',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('arms',nargs='+')
    p.add_argument('--frames',type=Path,nargs='+',required=True)
    p.add_argument('--strict',action='store_true')
    p.add_argument('--repeat',type=int,default=1)
    main(p.parse_args())
