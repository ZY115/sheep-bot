"""Matched pixel-to-click comparison on unseen synthetic Windows layouts.

All game inputs are generated locally. Neither a real device nor its stored
data are used. The controller has only the ordinary phone interface. The
post-game judge checks every accepted action before recording a result.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,as_completed
import hashlib
import json
import os
from pathlib import Path
from data import ROOT,GROUPS,make_set
from run import BASE,sha,indexed,pair
from record import write,rows
from pixels import LayerPlayer,Player,Stop,Screen,Session,solver,parameters,replace,cv2,windows_fonts,fakegame
import numpy
import PIL

HERE=Path(__file__).resolve().parent
SET='glass'
SEED=1561987547
N=320
DATA=BASE/SET
BUILD=BASE/'route72/observe.exe'
GEN=ROOT/'out/levels.exe'
POLICIES=('stock','safe7q','savepay50v1','stream2c200a1')
LOOK=replace(fakegame.REAL,width=780,height=1712,unit=11.226,left=30.8,top=355.7,
             bar_top=1387.,bar_gap=8.035)
CONFIG='glass-design.json'
FOLDER=BASE/'phone320'


def read(job):
    case,meta,sub=job
    source=sub/f'{case}.txt'
    assert sha(source)==meta['sha256']
    deck=[tuple(map(int,row.split()))for row in source.read_text().splitlines()]
    assert len(deck)==int(meta['n']) and all(0<=t<len(fakegame.ICONS) for x,y,z,t in deck)
    assert all(k%3==0 for k in Counter(t for x,y,z,t in deck).values())
    assert all(0<=LOOK.left+LOOK.unit*x<=LOOK.width-LOOK.unit*8 and
               0<=LOOK.top+LOOK.unit*y<=LOOK.bar_top-LOOK.unit*9 for x,y,z,t in deck)
    return deck


def design():
    data=indexed(DATA/'manifest.csv')
    assert set(data)==set(range(N)) and {int(r['seed']) for r in data.values()}==set(range(SEED,SEED+N))
    assert Counter(r['group'] for r in data.values())==Counter({g:N//len(GROUPS)for g in GROUPS})
    digests={r['sha256']for r in data.values()}
    assert len(digests)==N
    for name in ['dev','pilot','hold','lock','inspect','screen16','unstructured','open64']:
        for r in indexed(BASE/name/'manifest.csv').values():
            assert r['sha256'] not in digests and int(r['seed']) not in range(SEED,SEED+N)
    for i,m in data.items():read((i,m,DATA))
    params={k:parameters(k) for k in POLICIES}
    code=[ROOT/(n+'.py')for n in ('player','vision','items','slots','world','edges','fakegame','ponder','tape','guide')]
    code+=[HERE/(n+'.py') for n in ('phone_trial','device','pixels','visibility')]
    code.append(ROOT/'solver/__init__.py')
    fonts=Path(os.environ['WINDIR'])/'Fonts'
    return dict(schema=1,seed=SEED,n=N,generator=sha(GEN),exe=sha(BUILD),build=sha(BUILD.with_suffix('.json')),
                manifest=sha(DATA/'manifest.csv'),order=list(POLICIES),parameters=params,
                source={p.relative_to(ROOT).as_posix():sha(p) for p in code},
                fonts={t:sha(fonts/t) for t in ('msyh.ttc','seguiemj.ttf')},
                versions=dict(cv2=cv2.__version__,numpy=numpy.__version__,pillow=PIL.__version__),
                settings=dict(click_seed=0,lag=.30,flight=.42,vanish=.46,drop=0.,shots=.028,press=.083,
                              turns=240,threads=1,left=30.8,area_after=1),
                weights={v:sha(v) for p in params.values()for v in p.values() if v.endswith('.bin')},
                net=sha(solver.NET),blind=sha(ROOT/'solver/blind.bin'))


def setup():
    assert not DATA.exists() and not FOLDER.exists()
    assert sha(GEN)=='aad501d230e5aa66fed7540de92a73082fe1c4b31a0371a0cc4f66ed7c24aba0'
    make_set(DATA,ROOT,SEED,N//len(GROUPS),GROUPS,GEN)
    cfg=design()
    FOLDER.mkdir()
    p=FOLDER/CONFIG
    p.write_text(json.dumps(cfg,sort_keys=True,indent=2)+'\n')
    print('input',cfg['manifest'],'design',sha(p))


def judged(cards,moves):
    # Independent geometry and modular counts. A harmless animation miss
    # is a separate observation. It never consumes an actual card.
    n=len(cards)
    blocked=[sum(1<<j for j,(u,v,h,_) in enumerate(cards)
                 if h>z and abs(x-u)<8 and abs(y-v)<8) for x,y,z,_ in cards]
    left=(1<<n)-1
    held=Counter()
    peak=0
    overflow=0
    for i in moves:
        assert left&(1<<i) and not left&blocked[i]
        left^=1<<i
        t=cards[i][3]
        held[t]=(held[t]+1)%3
        peak=max(peak,sum(held.values()))
        overflow+=int(sum(held.values())>=7)
    room=sum(held.values())
    legal=sum(1 for i,(_,_,_,t) in enumerate(cards)
              if left&(1<<i) and not left&blocked[i] and (room<6 or (room==6 and held[t]==2)))
    return dict(remaining=left.bit_count(),bar=room,peak=peak,overflow=overflow,legal=legal)


def start():
    windows_fonts()
    cv2.setNumThreads(1)


def replay(job):
    spec,arm,dest=job
    case,meta,_=spec
    cards=read(spec)
    sim=Screen(cards,LOOK,seed=0,lag=.30,fly=.42,vanish=.46,deaf=0.)
    sim.accepted=[]
    sim.drop_clicks=0.
    kind=Player if arm=='stock' else LayerPlayer
    client=kind(sim,seconds=0,rollouts=240,threads=1,say=lambda *x:None,moves=0,undos=0,shuffles=0)
    client.layer_options=dict(area=1)
    client.review_mode='off'
    with Session(BUILD,solver.NET,parameters(arm))as session:
        solver.warm(session)
        session.search=0
        session.records.clear()
        client.session=session
        try:result=client.play(len(cards)+1)
        except Stop as err:result=type(err).__name__
    sim.sleep(2.)
    assert not sim.sent and not client.used and not client.revived
    moves=sim.accepted
    verdict=judged(cards,moves)
    assert verdict['remaining']==sim.left() and sim.left()+len(moves)==len(cards)
    assert (sim.status=='won')==(verdict['remaining']==verdict['bar']==0)
    synchronized=int(client.steps==len(moves))
    win=int(result==sim.status=='won' and synchronized and not verdict['overflow'])
    trace=json.dumps(moves).encode()
    row=dict(case=case,arm=arm,group=meta['group'],n=len(cards),win=win,result=result,device=sim.status,
             accepted=len(moves),steps=client.steps,synchronized=synchronized,frames=sim.frames,
             clicks=sim.clicks,wasted=sim.wasted,requests=len(session.records),searches=session.search,
             fixes=getattr(client,'corrections',0),path=hashlib.sha256(trace).hexdigest(),**verdict)
    name=dest/arm/str(case)
    # Numeric post-game trajectory stays local. A job with a complete
    # record never runs twice, even after a process interruption.
    name.with_suffix('.local').write_bytes(trace)
    tmp=name.with_suffix('.part')
    tmp.write_text(json.dumps(row)+'\n')
    tmp.rename(name.with_suffix('.json'))
    return case,arm


def collect(jobs,shard,digest,smoke):
    folder=BASE/'glass-smoke' if smoke else FOLDER
    src=BASE/'dev' if smoke else DATA
    if not smoke:
        p=FOLDER/CONFIG
        assert digest==sha(p) and design()==json.loads(p.read_text())
    items=indexed(src/'manifest.csv')
    count=4 if smoke else N
    picks=list(range(count))[shard[0]::shard[1]]
    assert picks and 0<=shard[0]<shard[1] and 1<=jobs<=16
    for arm in POLICIES:(folder/arm).mkdir(exist_ok=True,parents=True)
    work=[]
    for case in picks:
        for k in range(len(POLICIES)):
            arm=POLICIES[(k+case)%len(POLICIES)]
            if (folder/arm/f'{case}.json').exists():continue
            work.append(((case,items[case],src),arm,folder))
    print('pending',len(work),'cases',len(picks),flush=True)
    with ProcessPoolExecutor(max_workers=jobs,initializer=start) as pool:
        pending={pool.submit(replay,q):q for q in work}
        for n,f in enumerate(as_completed(pending),1):
            case,arm=f.result()
            if n==1 or n%8==0 or n==len(work):print(n,'/',len(work),'last',case,arm,flush=True)
    if not smoke:assert design()==json.loads((FOLDER/CONFIG).read_text())


def summary(data):
    def count(k):return sum(int(r[k]) for r in data.values())
    same=sum((r['result']=='won')!=(r['device']=='won') for r in data.values())
    stopped=sum(int(r['legal'])>0 for r in data.values() if not int(r['win']))
    return dict(n=len(data),wins=count('win'),accepted=count('accepted'),clicks=count('clicks'),frames=count('frames'),
                wasted=count('wasted'),requests=count('requests'),overflow=count('overflow'),
                unsynced=len(data)-count('synchronized'),terminal_mismatch=same,legal_at_stop=stopped,
                per_100=round(100*count('requests')/max(1,count('accepted')),3))


def report(smoke):
    folder=BASE/'glass-smoke' if smoke else FOLDER
    src=BASE/'dev' if smoke else DATA
    cases=indexed(src/'manifest.csv')
    allrows=[]
    runs={}
    for arm in POLICIES:
        data={}
        for case in range(4 if smoke else N):
            name=folder/arm/str(case)
            r=json.loads(name.with_suffix('.json').read_text())
            trace=name.with_suffix('.local').read_bytes()
            assert r['case']==case and r['arm']==arm and r['group']==cases[case]['group']
            assert r['path']==hashlib.sha256(trace).hexdigest() and r['accepted']==len(json.loads(trace))
            verified=judged(read((case,cases[case],src)),json.loads(trace))
            assert all(r[k]==v for k,v in verified.items())
            assert r['win']==int(r['result']==r['device']=='won' and r['synchronized'] and not r['overflow'])
            data[case]=r
            allrows.append(r)
        runs[arm]=data
    comparisons=[]
    groups=[]
    for arm,d in runs.items():
        p=pair(runs['stock'],d)
        lo,hi=p.pop('ci95_pp')
        comparisons.append(dict(arm=arm,**summary(d),**p,low=lo,high=hi))
        print(comparisons[-1])
        for group in GROUPS:
            sub={i:r for i,r in d.items() if r['group']==group}
            if sub:groups.append(dict(arm=arm,group=group,**summary(sub)))
    write(folder/'trials.csv',allrows)
    write(folder/'pairs.csv',comparisons)
    write(folder/'families.csv',groups)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['setup','run','report'])
    p.add_argument('--jobs',type=int,default=8)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--digest')
    p.add_argument('--shard',nargs=2,type=int,default=(0,1))
    args=p.parse_args()
    if args.action=='setup':setup()
    elif args.action=='run':collect(args.jobs,args.shard,args.digest,args.smoke)
    else:report(args.smoke)
