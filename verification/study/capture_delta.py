"""Locate the first observable disagreement when only the capture schedule changes.

Replay the cached synthetic development trials. Send only the normal public
observations to the pinned solver. In a separate post-play pass, compare the
first differing inputs, outputs, confirmations and effective actions. No
frames, card coordinates or action logs are exported from this directory.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from itertools import zip_longest
import argparse
import json
import os
import sys
import hashlib

import observe_study as study
from record import write,rows,sha,BASE

TRIAL=BASE/'field82'
DIGEST='cc979f6012839244fe1606c9d28765bc90afcb3a488d608d1426937a1dfa2870'
ARMS=('0x0','15x0')


def unpack(text):
    lines=iter(text.splitlines())
    head=next(lines).split()
    parts={'settings':list(map(int,head))}
    def take(tag):
        a,*xs=next(lines).split()
        assert a==tag
        return tuple(map(int,xs))
    for key in ('bar','cleared','out'):
        parts[key]=take(key)
    def many(key):
        n,=take(key)
        return [tuple(map(int,next(lines).split())) for _ in range(n)]
    tiles=many('tiles')
    parts['bright']=[t for t in tiles if t[5]]
    parts['dim']=[t for t in tiles if not t[5]]
    parts['past']=many('past')
    parts['last']=take('last')
    parts['fog']=many('fog')
    parts['mind']=list(lines)
    return parts


def name(out):
    return next((line[5:].strip()for line in out.splitlines()if line.startswith('line ')),'')


def replay(args):
    i,arm,dest=args
    cfg=json.loads((TRIAL/'design.json').read_bytes())
    cases,tasks=study.selected(cfg['per'])
    sessions=[]
    events=[]
    class Capture(study.Session):
        def __init__(self,*a,**kw):
            super().__init__(*a,**kw)
            sessions.append(self)
    class Observed(study.Registered):
        def watch(self,*a,**kw):
            current=self.steps
            result=super().watch(*a,**kw)
            events.append(('watch',current,self.sequence[-1],self.ordinal))
            return result
        def confirm(self,brief=False):
            result=super().confirm(brief)
            events.append(('confirm',self.steps,(brief,result is not None),self.ordinal))
            return result
    session,observer=study.Session,study.Registered
    study.Session,study.Registered=Capture,Observed
    try:study.one(cfg,DIGEST,dest,i,cases[i],tasks[i],arm)
    finally:study.Session,study.Registered=session,observer
    for suffix in ('.local','.json'):
        fn=Path(arm)/(str(i)+suffix)
        assert sha(dest/fn)==sha(TRIAL/fn),fn
    batch,=sessions
    assert len(batch.records)==json.loads((dest/arm/(str(i)+'.json')).read_bytes())['requests']
    return i,arm,batch.records,events


def differing(a,b):
    return next((i for i,(x,y) in enumerate(zip_longest(a,b))if x!=y),min(len(a),len(b)))


def diff(i,data,events,folder):
    x,y=[data[i,arm] for arm in ARMS]
    t,u=[events[i,arm] for arm in ARMS]
    j=differing(x,y)
    steps=[json.loads((folder/a/f'{i}.local').read_bytes()) for a in ARMS]
    count=differing(*steps)
    verdict=differing([e[:3]for e in t],[e[:3] for e in u])
    e=t[verdict] if verdict<len(t)else None
    f=u[verdict] if verdict<len(u)else None
    first=[r[j]if len(r)>j else None for r in (x,y)]
    inputs=['']*2
    if all(first):
        inputs=[unpack(v[0])for v in first]
        keys=[k for k in inputs[0]if inputs[0][k]!=inputs[1][k]]
        change=' '.join(keys)
        assert keys or first[0][0]==first[1][0]
        before,after=[s['settings'][8]-1 for s in inputs]
        assert keys or first[0][1]==first[1][1]
        out=int(name(first[0][1])!=name(first[1][1]))
    else:
        change='end'
        before=after=out=-1
    print('case',i,'moves',count,'changed fields',change,'at',before,after,
          'different plan',out,'first event',e,f,flush=True)
    return dict(case=i,common_moves=count,same_moves=int(steps[0]==steps[1]),
                common_requests=j,step_old=before,step_new=after,changed_fields=change,
                plan_changed=out,common_events=verdict,
                event_step_old=e[1] if e else -1,event_step_new=f[1]if f else -1,
                event_old=e[0]if e else 'end',event_new=f[0]if f else 'end')


def main(a):
    assert sha(TRIAL/'design.json')==DIGEST
    cfg=json.loads((TRIAL/'design.json').read_bytes())
    assert cfg['params']==study.parameters(cfg['policy']) and sha(Path(cfg['binary']))==cfg['exe']
    assert all(sha(Path(f))==h for f,h in cfg['model'].items())
    table={(int(r['case']),r['arm']):r for r in rows(TRIAL/'trials.csv')}
    ids=[i for i in cfg['ids']if any(table[i,ARMS[0]][k]!=table[i,ARMS[1]][k]
                                     for k in ('verdicts','path'))]
    assert len(ids)==11 and 1<=a.jobs<=16
    a.dest.mkdir()
    for arm in ARMS:(a.dest/arm).mkdir()
    inputs=list((i,arm,a.dest) for i in ids for arm in ARMS)
    data,events={},{}
    with ProcessPoolExecutor(a.jobs,initializer=study.start)as pool:
        for i,arm,session,record in pool.map(replay,inputs,chunksize=1):
            data[i,arm],events[i,arm]=session,record
    summary=[diff(i,data,events,a.dest)for i in ids]
    write(a.dest/'comparison.csv',summary)
    version=dict(source=sha(__file__),design=DIGEST,
                 comparison=sha(a.dest/'comparison.csv'),jobs=a.jobs,replays=len(inputs))
    (a.dest/'config.json').write_text(json.dumps(version,indent=2)+'\n')
    print(version)


if __name__=='__main__':
    if not __debug__ or sys.platform!='win32':raise RuntimeError('Windows with assertions required')
    parser=argparse.ArgumentParser()
    parser.add_argument('dest',type=Path)
    parser.add_argument('--jobs',type=int,default=16)
    main(parser.parse_args())
