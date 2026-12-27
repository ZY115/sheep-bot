"""Small offline trials of public camera registration and capture control.

Only the synthetic phone is accessible to the policy. The judge checks
physical card IDs after each trial and again during numeric export.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import argparse
import hashlib
import json
import os
from registration import Registered
from phone_trial import (BASE,ROOT,LOOK,HERE,Screen,Session,GROUPS,indexed,start,
                         parameters,Stop,read,judged,solver,sha,summary,write,pair)
from noisy_trial import CONDITIONS,Taps,assign
from dataclasses import replace
import sampling


def sample(a):
    """One trace on the repeatedly studied reconstruction for pixel_audit."""
    selected=[]
    class Client(Registered):
        alignment=a.align
        def __init__(self,*args,**kw):
            super().__init__(*args,**kw)
            selected.append(self)
    source=sampling.Samples
    sampling.Samples=Client
    try:
        sampling.simulate(a)
    finally:sampling.Samples=source
    player,=selected
    cfg=dict(program=sha(__file__),client=sha(HERE/'registration.py'),calibration=sha(HERE/'calibration.py'),
             observer=sha(a.out/'observer.json'),alignment=a.align,offset=player.offset,
             muted=player.muted,affected=player.dim_changes,postponed=player.postponed)
    with (a.out/'registration.json').open('x')as f:json.dump(cfg,f,indent=2)
    print(cfg,flush=True)


def one(plan,digest,dest,i,meta,task,arm):
    level,seed=task
    no=CONDITIONS[level]
    cards=read((i,meta,BASE/'dev'))
    dev=Screen(cards,replace(LOOK,left=no['left']),seed=seed,lag=no['lag'],fly=no['fly'],
               vanish=no['vanish'],deaf=0.)
    dev.accepted=[]
    dev.drop_clicks=no['drop']
    dev.rng=Taps(seed,dev.drop_clicks)
    mode,align=plan['arms'][arm]
    client=Registered(dev,seconds=0,rollouts=240,threads=1,say=lambda *args:None,
                      moves=0,shuffles=0,undos=0)
    client.mode=mode
    client.alignment=align
    client.layer_options=dict(area=1)
    client.review_mode='off'
    with Session(Path(plan['binary']),solver.NET,plan['params'])as session:
        solver.warm(session)
        session.search=0
        session.records.clear()
        client.session=session
        try:outcome=client.play(len(cards)+1)
        except Stop as err:outcome=type(err).__name__
    dev.sleep(2.)
    assert not dev.sent and not dev.touches and not client.used and not client.revived
    assert sum(client.totals.values())==dev.frames
    moves=dev.accepted
    assert len(moves)+dev.wasted==dev.clicks
    checked=judged(cards,moves)
    assert checked['remaining']==dev.left() and len(cards)==dev.left()+len(moves)
    assert (dev.status=='won')==(checked['remaining']==checked['bar']==0)
    sync=int(client.steps==len(moves))
    win=int(outcome==dev.status=='won'and sync and not checked['overflow'])
    trace=json.dumps(moves).encode()
    dx,dy=client.offset or (0,0)
    record=dict(case=i,arm=arm,group=meta['group'],design=digest,condition=level,
                n=len(cards),result=outcome,device=dev.status,win=win,steps=client.steps,
                clicks=dev.clicks,wasted=dev.wasted,dropped=dev.rng.misses,rng_count=dev.rng.draws,
                accepted=len(moves),synchronized=sync,path=hashlib.sha256(trace).hexdigest(),
                requests=len(session.records),frames=dev.frames,searches=session.search,
                verdicts=hashlib.sha256(json.dumps(client.sequence).encode()).hexdigest(),
                aligned=int(bool(dx or dy)),muted=client.muted,affected=client.dim_changes,
                postponed=sum(client.postponed.values()),fixes=client.corrections,**checked)
    stem=dest/arm/str(i)
    stem.with_suffix('.local').write_bytes(trace)
    temp=stem.with_suffix('.part')
    temp.write_text(json.dumps(record)+'\n')
    temp.rename(stem.with_suffix('.json'))
    return i,arm


def selected(per):
    meta=indexed(BASE/'dev/manifest.csv')
    limits=Counter()
    cases={}
    for i,m in sorted(meta.items()):
        group=m['group']
        if limits[group]<per:
            cases[i]=m
            limits[group]+=1
    assert limits==Counter({g:per for g in GROUPS})
    return cases,assign(meta,len(meta))


def configure(a):
    meta,setup=selected(a.per)
    params=parameters(a.policy)
    arms={}
    for text in a.variants:
        mode,align=map(int,text.split('x'))
        if mode not in (0,3,7,11,15)or not 0<=align<=7:raise ValueError(text)
        if text in arms:raise ValueError('Repeated arm')
        arms[text]=[mode,align]
    assert len(arms)>1 and a.per%4==0
    return dict(schema=1,dataset='dev',policy=a.policy,manifest=sha(BASE/'dev/manifest.csv'),
                params=params,binary=Path(a.exe).as_posix(),exe=sha(a.exe),net=sha(solver.NET),
                model={f:sha(f)for f in params.values()if f.endswith('.bin')},
                per=a.per,ids=sorted(meta),arms=arms,protocol=CONDITIONS,
                schedule=hashlib.sha256(json.dumps(setup,sort_keys=True).encode()).hexdigest(),
                files={p.name:sha(p)for p in [Path(__file__),*(HERE/(n+'.py')for n in
                       ('registration','sampling','calibration','noisy_trial','phone_trial',
                        'visibility','device','pixels','decider','prefix')),
                       *(ROOT/(n+'.py')for n in ('player','vision','world','fakegame'))]})


def batch(a):
    cfg=configure(a)
    where=a.out
    path=where/'design.json'
    if a.action=='setup':
        where.mkdir()
        with path.open('x',encoding='utf8',newline='\n')as f:json.dump(cfg,f,indent=2)
        print('configuration',sha(path),flush=True)
        return
    if not a.digest or a.digest!=sha(path) or json.loads(path.read_text())!=cfg:
        raise ValueError('Different configuration')
    cases,tasks=selected(a.per)
    arms=list(cfg['arms'])
    if a.action=='run':
        for arm in arms:(where/arm).mkdir(exist_ok=True)
        with ProcessPoolExecutor(a.jobs,initializer=start)as pool:
            pending=[]
            for i in sorted(cases):
                for j in range(len(arms)):
                    arm=arms[(j+i)%len(arms)]
                    if not (where/arm/(str(i)+'.json')).is_file():
                        pending.append(pool.submit(one,cfg,a.digest,where,i,cases[i],tasks[i],arm))
            for k,f in enumerate(as_completed(pending),1):
                f.result()
                if k%10==0 or k==len(pending):print(k,len(pending),flush=True)
    else:
        from noisy_trial import verify_row
        data={arm:{i:verify_row(BASE/'dev',where,m,i,tasks[i],arm,a.digest)
                   for i,m in cases.items()}for arm in arms}
        details=[]
        contrasts=[]
        for arm,r in data.items():
            for axis in ('all',*CONDITIONS):
                ids=[i for i in cases if axis=='all'or tasks[i][0]==axis]
                subset={i:r[i]for i in ids}
                detail=dict(arm=arm,level=axis,**summary(subset))
                for field in ('postponed','affected','aligned','muted','dropped','searches'):
                    detail[field]=sum(r[i][field]for i in ids)
                details.append(detail)
                if axis=='all':print(detail,flush=True)
        for j,arm in enumerate(arms):
            b=data[arm]
            for old in arms[:j]:
                x=data[old]
                for level in ('all',*CONDITIONS):
                    ids=[i for i in cases if level=='all'or tasks[i][0]==level]
                    diff=pair({i:x[i]for i in ids},{i:b[i]for i in ids})
                    lo,hi=diff.pop('ci95_pp')
                    matches=[i for i in ids if x[i]['path']==b[i]['path']]
                    metrics=dict(reference=old,arm=arm,level=level,n=len(ids),**diff,low=lo,high=hi,
                                 changed_verdicts=sum(x[i]['verdicts']!=b[i]['verdicts']for i in ids),
                                 matched=len(matches),before=sum(x[i]['frames']for i in matches),
                                 after=sum(b[i]['frames']for i in matches))
                    contrasts.append(metrics)
                    if level=='all':print(metrics,flush=True)
        write(where/'trials.csv',[v for d in data.values()for v in d.values()])
        write(where/'groups.csv',details)
        write(where/'contrasts.csv',contrasts)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['sample','setup','run','report'])
    parser.add_argument('exe',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('policy')
    parser.add_argument('--jobs',type=int,default=16)
    parser.add_argument('--per',type=int,choices=(4,8,12,16,20,24,28,32),default=8)
    parser.add_argument('--digest')
    parser.add_argument('--variants',nargs='+',default=['0x0','15x0','15x7'])
    parser.add_argument('--mode',type=int,choices=(0,3,7,11,15),default=15)
    parser.add_argument('--align',type=int,choices=range(8),default=7)
    for name,value in dict(drop=.0,left=30.8,lag=.30,fly=.42,vanish=.46,hasty=0.,deaf=0.).items():
        parser.add_argument('--'+name,type=float,default=value)
    parser.add_argument('--seed',type=int,default=0)
    parser.set_defaults(area=1,trace=True,archived=False,verbose=False,weighted=False,
                        only_missing=False,recognized=False)
    a=parser.parse_args()
    if not 1<=a.jobs<=16 or not 0<=a.drop<=a.drop+a.hasty<1 or min(a.deaf,a.fly,a.lag,a.vanish)<0:
        parser.error('invalid simulator parameters')
    if a.action=='sample':
        a.out.mkdir()
        start()
        sample(a)
    else:batch(a)
