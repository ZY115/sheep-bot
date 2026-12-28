"""Paired Windows recognition trials with fixed animation and tap noise.

No process can direct taps to a physical device. Each policy gets only the
standard in-memory screen interface. We validate accepted actions against the
separate geometry judge after the controller has stopped.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,as_completed
import hashlib
import json
import os
from pathlib import Path
import random
import sys

from phone_trial import (BASE,ROOT,HERE,GEN,LOOK,GROUPS,make_set,sha,indexed,write,pair,read,
                         judged,start,summary,Screen,Session,parameters,solver,Player,LayerPlayer,
                         replace,Stop,cv2,PIL,numpy)
from sampling import Samples

N=480
SEED=1746267139
DATA=BASE/'shifts480'
DEST=BASE/'phone480'
SELECTION=BASE/'confirm-lock/selection.json'
CONFIG='noise-design.json'
ARMS=('stock','selected','sparse')
CONDITIONS={
    'normal':dict(left=30.8,lag=.30,fly=.42,vanish=.46,drop=0.),
    'miss':dict(left=30.8,lag=.30,fly=.42,vanish=.46,drop=.03),
    'shift':dict(left=27.4,lag=.24,fly=.38,vanish=.38,drop=.03),
    'late':dict(left=30.8,lag=.36,fly=.52,vanish=.59,drop=.03),
}


class Sparse(Samples):
    mode=3


class Taps(random.Random):
    """Identical random number per attempted tap index in all matched arms."""
    def __init__(self,seed,rate):
        super().__init__(seed)
        self.rate=rate
        self.draws=0
        self.misses=0

    def random(self):
        value=super().random()
        self.draws+=1
        self.misses+=value<self.rate
        return value


def assign(cases,count):
    rank=Counter()
    setups={}
    for i in range(count):
        group=cases[i]['group']
        index=(rank[group]+list(GROUPS).index(group))%len(CONDITIONS)
        rank[group]+=1
        setups[i]=(list(CONDITIONS)[index],15365711993+1000003*i)
    if count==N:
        assert all(Counter(setups[i][0] for i,c in cases.items()if c['group']==g)==
                   Counter({name:12 for name in CONDITIONS})for g in GROUPS)
    return setups


def preflight(source,records,count):
    options=assign(records,count)
    for i in range(count):
        deck=read((i,records[i],source))
        left=CONDITIONS[options[i][0]]['left']
        assert all(0<=left+LOOK.unit*x<=LOOK.width-LOOK.unit*8 for x,y,z,t in deck)
    return options


def design():
    config=json.loads(SELECTION.read_text())
    assert config['dataset']=='lock' and config['policies']==['stock',config['primary']]
    key=config['primary']
    build=BASE/('route'+config['build'][1:])/'observe.exe'
    direct=parameters(key)
    assert direct=={k:str(v)for k,v in config['settings'][key].items()if k.startswith('STUDY_')}
    assert not parameters('stock')
    assert all(sha(p)==digest for p,digest in config['models'].items())
    info=json.loads(build.with_suffix('.json').read_text())
    assert info['exe']==sha(build) and info['platform']=='win32'
    manifest=indexed(DATA/'manifest.csv')
    assert set(manifest)==set(range(N))
    assert {int(r['seed'])for r in manifest.values()}==set(range(SEED,SEED+N))
    digests={r['sha256']for r in manifest.values()}
    assert len(digests)==N
    for src in ('dev','pilot','hold','lock','inspect','screen16','unstructured','open64','glass'):
        for meta in indexed(BASE/src/'manifest.csv').values():
            assert meta['sha256'] not in digests and int(meta['seed'])not in range(SEED,SEED+N)
    setups=preflight(DATA,manifest,N)
    fonts=Path(os.environ['WINDIR'])/'Fonts'
    files=[ROOT/(t+'.py')for t in ('player','vision','items','slots','world','edges','fakegame',
                                   'ponder','tape','guide','solver/__init__')]
    files.extend(HERE/(t+'.py')for t in ('phone_trial','noisy_trial','sampling','device',
                                          'pixels','visibility','decider','prefix','run','record'))
    return dict(schema=1,selection=sha(SELECTION),primary=key,seed=SEED,n=N,
                arms=list(ARMS),conditions=CONDITIONS,click_seed_rule='15365711993+1000003*case',
                schedule=hashlib.sha256(json.dumps(setups,sort_keys=True).encode()).hexdigest(),
                models=config['models'],params=direct,exe=info['exe'],route=build.relative_to(BASE).as_posix(),
                build=sha(build.with_suffix('.json')),generator=sha(GEN),manifest=sha(DATA/'manifest.csv'),
                versions=dict(cv2=cv2.__version__,numpy=numpy.__version__,pillow=PIL.__version__,
                              python=sys.version.split()[0]),
                fonts={t:sha(fonts/t)for t in ('msyh.ttc','seguiemj.ttf')},
                settings=dict(turns=240,threads=1,shots=.028,press=.083,max_moves='deck+1',
                              area=1,review='off',items=0,slow_mode=3),
                code={p.relative_to(ROOT).as_posix():sha(p)for p in files})


def prepare(selection):
    assert selection and sha(SELECTION)==selection
    assert not DEST.exists() and not DATA.exists()
    assert sha(GEN)=='aad501d230e5aa66fed7540de92a73082fe1c4b31a0371a0cc4f66ed7c24aba0'
    make_set(DATA,ROOT,SEED,N//len(GROUPS),GROUPS,GEN)
    cfg=design()
    DEST.mkdir()
    with (DEST/CONFIG).open('x',newline='\n') as f:
        json.dump(cfg,f,indent=2,sort_keys=True)
        f.write('\n')
    print('manifest',cfg['manifest'],'design',sha(DEST/CONFIG))


def verified(smoke,digest):
    if smoke:
        src=BASE/'dev'
        folder=BASE/'shifts-smoke'
        cfg=dict(route='route80/observe.exe',primary='bothRd48',params=parameters('bothRd48'))
        count=8
        digest='smoke'
    else:
        assert digest and sha(DEST/CONFIG)==digest
        cfg=design()
        assert cfg==json.loads((DEST/CONFIG).read_text())
        src,folder,count=DATA,DEST,N
    items=indexed(src/'manifest.csv')
    plan=preflight(src,items,count)if smoke else assign(items,count)
    return src,folder,cfg,count,items,plan,digest


def play(spec,task,arm,folder,cfg,digest):
    case,meta,src=spec
    deck=read(spec)
    condition,seed=task
    p=CONDITIONS[condition]
    screen=Screen(deck,replace(LOOK,left=p['left']),seed=seed,lag=p['lag'],fly=p['fly'],vanish=p['vanish'],deaf=0.)
    screen.accepted=[]
    screen.drop_clicks=p['drop']
    screen.rng=Taps(seed,p['drop'])
    kind={'stock':Player,'selected':LayerPlayer,'sparse':Sparse}[arm]
    client=kind(screen,seconds=0,rollouts=240,threads=1,say=lambda *x:None,moves=0,undos=0,shuffles=0)
    client.layer_options=dict(area=1)
    client.review_mode='off'
    opts={}if arm=='stock'else cfg['params']
    with Session(BASE/cfg['route'],solver.NET,opts)as session:
        solver.warm(session)
        session.search=0
        session.records.clear()
        client.session=session
        try:result=client.play(len(deck)+1)
        except Stop as err:result=type(err).__name__
    screen.sleep(2.)
    assert not screen.touches and not screen.sent and not client.used and not client.revived
    if arm=='sparse':assert sum(client.totals.values())==screen.frames
    moves=screen.accepted
    assert screen.clicks==screen.wasted+len(moves)
    score=judged(deck,moves)
    assert score['remaining']==screen.left()and len(moves)+screen.left()==len(deck)
    assert (screen.status=='won')==(score['bar']==score['remaining']==0)
    sync=int(client.steps==len(moves))
    win=int(result==screen.status=='won' and sync and not score['overflow'])
    trace=json.dumps(moves).encode()
    row=dict(case=case,design=digest,arm=arm,condition=condition,group=meta['group'],n=len(deck),
             win=win,result=result,device=screen.status,accepted=len(moves),steps=client.steps,
             synchronized=sync,frames=screen.frames,clicks=screen.clicks,wasted=screen.wasted,
             rng_count=screen.rng.draws,dropped=screen.rng.misses,requests=len(session.records),
             searches=session.search,fixes=getattr(client,'corrections',0),
             path=hashlib.sha256(trace).hexdigest(),**score)
    name=folder/arm/str(case)
    name.with_suffix('.local').write_bytes(trace)
    tmp=name.with_suffix('.part')
    tmp.write_text(json.dumps(row)+'\n')
    tmp.rename(name.with_suffix('.json'))
    return case,arm


def collect(args):
    src,folder,cfg,count,items,plan,digest=verified(args.smoke,args.digest)
    i,n=args.shard
    assert 0<=i<n<=count and 1<=args.jobs<=16
    for arm in ARMS:(folder/arm).mkdir(parents=True,exist_ok=True)
    todo=[]
    for case in range(i,count,n):
        for j in range(len(ARMS)):
            arm=ARMS[(j+case)%len(ARMS)]
            path=folder/arm/f'{case}.json'
            if path.exists():
                assert json.loads(path.read_text())['design']==digest
                continue
            todo.append(((case,items[case],src),plan[case],arm,folder,cfg,digest))
    print('pending',len(todo),'shard',i,n,flush=True)
    if not todo:return
    with ProcessPoolExecutor(max_workers=args.jobs,initializer=start)as pool:
        futures=[pool.submit(play,*task)for task in todo]
        for k,job in enumerate(as_completed(futures),1):
            case,arm=job.result()
            if k==1 or k%12==0 or k==len(todo):print(k,'/',len(todo),'last',case,arm,flush=True)
    if not args.smoke:assert design()==cfg


def verify_row(src,folder,meta,i,task,arm,digest):
    path=folder/arm/str(i)
    record=json.loads(path.with_suffix('.json').read_text())
    trace=path.with_suffix('.local').read_bytes()
    moves=json.loads(trace)
    deck=read((i,meta,src))
    result=judged(deck,moves)
    condition,seed=task
    assert all(record[k]==v for k,v in result.items())
    assert record['design']==digest and record['arm']==arm and record['case']==i
    assert record['condition']==condition and record['group']==meta['group']
    assert record['n']==len(deck) and record['path']==hashlib.sha256(trace).hexdigest()
    assert record['accepted']==len(moves) and len(moves)+record['wasted']==record['clicks']
    assert record['synchronized']==int(record['steps']==len(moves))
    assert (record['device']=='won')==(result['bar']==result['remaining']==0)
    assert record['win']==int(record['result']==record['device']=='won' and record['synchronized']
                             and not result['overflow'])
    assert record['accepted']<=record['rng_count']<=record['clicks']
    generator=random.Random(seed)
    assert record['dropped']==sum(generator.random()<CONDITIONS[condition]['drop']
                                  for _ in range(record['rng_count']))
    assert record['dropped']<=record['wasted']
    return record


def report(args):
    src,folder,cfg,count,items,plan,digest=verified(args.smoke,args.digest)
    data={arm:{i:verify_row(src,folder,items[i],i,plan[i],arm,digest)
               for i in range(count)}for arm in ARMS}
    report=[]
    contrasts=[]
    def measure(axis,setting,ids):
        if len(ids)<2:return
        members={arm:{i:d[i]for i in ids}for arm,d in data.items()}
        for arm,sub in members.items():
            s=summary(sub)
            report.append(dict(axis=axis,level=setting,arm=arm,**s,
                               dropped=sum(r['dropped']for r in sub.values()),
                               frames_100=round(100*s['frames']/max(1,s['accepted']),3)))
            if axis=='all':print(report[-1])
        for old,new in [('stock','selected'),('selected','sparse'),('stock','sparse')]:
            a,b=members[old],members[new]
            diff=pair(a,b)
            lo,hi=diff.pop('ci95_pp')
            contrasts.append(dict(axis=axis,level=setting,reference=old,arm=new,n=len(ids),
                                  **diff,low=lo,high=hi,frames=sum(b[i]['frames']-a[i]['frames']for i in ids),
                                  matched_frames=sum(b[i]['frames']-a[i]['frames']for i in ids
                                                     if a[i]['path']==b[i]['path'])))
            if axis=='all':print(contrasts[-1])
    measure('all','all',range(count))
    for key,levels in [('condition',CONDITIONS),('group',GROUPS)]:
        for value in levels:measure(key,value,[i for i,r in data['stock'].items()if r[key]==value])
    write(folder/'trials.csv',[r for d in data.values()for r in d.values()])
    write(folder/'summary.csv',report)
    write(folder/'pairs.csv',contrasts)


if __name__=='__main__':
    if not __debug__ or sys.platform!='win32':raise RuntimeError('Windows with assertions required')
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['setup','run','report'])
    p.add_argument('--selection')
    p.add_argument('--digest')
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--jobs',type=int,default=16)
    p.add_argument('--shard',nargs=2,type=int,default=(0,1))
    args=p.parse_args()
    if args.action=='setup':
        if args.smoke or not args.selection:p.error('specify --selection')
        prepare(args.selection)
    elif args.action=='run':collect(args)
    else:report(args)
