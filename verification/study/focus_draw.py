"""Controlled public observations of a failure. Every action precedes judging.

Private pixel logs and card correspondences stay in the local study folder.
The public result has only counts, root-relative action indices and scores.
"""
from collections import Counter
import csv
import json
from pathlib import Path
import subprocess
from record import BASE,ROOT,write
from run import sha
from pixel_audit import parse
from reconstructed import solver,Session,parameters,start_at

HERE=Path(__file__).parent
SOURCE=BASE/'pixel78c'/'duet2e4000d'
JUDGE=BASE/'pxcheck78c'/'diagnostic'/'0.labels.csv'
STEER=BASE/'route79/observe.exe'
TOOL=BASE/'probe-draw.exe'


def public(s,step):
    query,answer=next((q,r)for q,r in s['frames']if parse(q)[0]==step)
    code=query.splitlines()
    n,tiles=parse(query)
    idx=next(i for i,row in enumerate(code)if row.startswith('tiles '))
    bar=tuple(map(int,code[1].split()[2:]))
    k=int(code[0].split()[0])
    history=[tuple(map(int,row.split())) for row in code[idx+len(tiles)+2:idx+len(tiles)+2+n]]
    assert len(history)==step
    assert sorted(bar)==[t for t in range(k) for _ in range(sum(r[3]==t for r in history)%3)]
    return query,answer,bar,history,k,tiles


def project(s,step):
    g,v=start_at(0,.4,permute=39818)
    for q in s['actions'][:step]:
        row=next(r for r in g.left if r[0]==q)
        _,x,y,t,_=row
        assert g.take(solver.Tile(x,y,1000,t))==q
    return g.observe()


def variants(s,step):
    q,a,bar,h,k,tiles=public(s,step)
    geom=project(s,step)
    base={(x,y,t):i for i,(x,y,z,t,p,b) in enumerate(tiles)if b}
    assert len(base)==sum(z[-1]for z in tiles)
    assert set(base)=={(t.x,t.y,t.kind)for t in geom.tiles if t.lit}
    prior={(t.x,t.y,t.kind):max(0,t.pile)for t in geom.tiles}
    assert len(geom.tiles)==len(prior)
    assert sorted(geom.bar)==sorted(bar) and len(geom.past)==len(h)
    # Keep the sensor's history, symbol mapping, order and *all* non-tile
    # fields fixed. Change just the two disputed kinds of tile observation.
    for mask in range(4):
        obs=[]
        for x,y,z,t,p,b in tiles:
            key=(x,y,t)
            if not b and mask&2 and key not in prior:continue
            if mask&1 and b:p=prior[key]
            obs.append((x,y,z,t,p,b))
        if mask==3:assert {(x,y,t)for x,y,z,t,p,b in obs}==set(prior)
        yield mask,base,bar,h,k,obs,query_with(q,obs),a


def query_with(q,obs):
    lines=q.splitlines()
    k=next(i for i,r in enumerate(lines)if r.startswith('tiles '))
    n=int(lines[k].split()[1])
    lines[k:k+1+n]=[f'tiles {len(obs)}']+[' '.join(map(str,r))for r in obs]
    return '\n'.join(lines)


def describe(base,bar,h,k,obs):
    rows=sorted(obs,key=lambda row:-row[2])
    seen=Counter(p[3]for p in h)
    seen.update(r[3]for r in rows)
    opened={}
    fixed=[f'{bar.count(t)} {seen[t]}'for t in range(k)]
    for i,(x,y,z,t,p,b)in enumerate(rows):
        parents=sum(1<<j for j,(a,c,m,*_)in enumerate(rows[:i])
                    if abs(a-x)<8 and abs(c-y)<8 and m>z)
        assert bool(b)==(parents==0) and t>=0
        if b:opened[i]=base[x,y,t]
        fixed.append(f'{t} {max(0,p)} {parents}')
    return opened,'\n'.join(fixed)


def call(conditions):
    service=subprocess.run([TOOL],input=''.join(request for request,mapping in conditions),
                           capture_output=True,text=True,check=True)
    values=[]
    assert len(service.stdout.splitlines())==len(conditions)
    for (_,mapping),row in zip(conditions,service.stdout.splitlines()):
        known,budget,*scores=map(int,row.split())
        assert not budget and len(scores)==5*len(mapping)
        actions={}
        for n in range(0,len(scores),5):
            j,num,den,work,unknown=scores[n:n+5]
            assert not unknown
            actions[mapping[j]]=(num,den,work)
        values.append((known,actions))
    return values


def first(answer):
    choice=next(v for v in answer.splitlines()if v.startswith('line '))
    return int(choice.split()[1])


def run(dest=None):
    log=json.loads(SOURCE.with_suffix('.json').read_text(encoding='utf8'))
    s=json.loads(SOURCE.with_suffix('.local').read_text(encoding='utf8'))
    import hashlib
    assert log['path']==hashlib.sha256(json.dumps(s['actions']).encode()).hexdigest()
    assert (log['accepted'],log['policy'])==(102,'duet2e4000d')
    step=100
    policies=['duet2e4000d','late12500u50d','slack6500u50z0d','rfit5e12d','credit3e3000d',
              'twiceDFirst','twiceD3s3b100f0m0','twiceD3s3b100f1m0','twiceD3s3b100f3m0',
              'twiceD3s3b100f0m1','twiceD3s3b100f0m2','twiceD3s3b100f0m4']
    results=[];actions=[];config={}
    views=list(variants(s,step))
    for name in policies:
        cfg=parameters(name)
        config[name]=dict(parameters=cfg,checks={n:sha(v)for n,v in cfg.items() if v.endswith('.bin')})
        assert not any(k in cfg for k in ['STUDY_MAINTAIN','STUDY_ORIENTATION','STUDY_CHAIN'])
        with Session(STEER,solver.NET,cfg)as session:
            for mask,base,bar,h,k,obs,q,a in views:
                selected=first(session.request(q,30))
                x,y,_,t,p,b=obs[selected]
                assert b
                j=base[x,y,t]
                if not mask and name==policies[0]:
                    assert j==first(a)==5
                results.append(dict(mask=mask,policy=name,tiles=len(obs),bright=len(base),pile=p,action=j))
    for mask,base,bar,h,k,obs,q,a in views:
        piles={base[x,y,t]:p for x,y,z,t,p,b in obs if b}
        opened,fixed=describe(base,bar,h,k,obs)
        settings=[(d,b,rule)for d in [2,3]for b in [0,100]for rule in [0,1,2,4]]
        inputs=[(f'{len(obs)} {k} {d} {b} {rule}\n{fixed}\n',opened)for d,b,rule in settings]
        for (d,b,rule),(known,values)in zip(settings,call(inputs)):
            max_score=max(num for num,den,work in values.values())
            for i,(num,den,work)in values.items():
                actions.append(dict(mask=mask,tiles=len(obs),depth=d,bonus=b,prior=rule,
                                    known=known//8,action=i,pile=piles[i],num=num,den=den,
                                    best=int(num==max_score),nodes=work))
    # Only now, after finishing the public computations, open the labels.
    with JUDGE.open()as f:
        ids={(x,y):i for (x,y,t),i in base.items()}
        labels={ids[int(r['x']),int(r['y'])]:int(r['status']) for r in csv.DictReader(f)
                if int(r['after'])==step and int(r['legal'])}
    assert len(labels)==len(base)==12 and set(labels.values())=={0,1}
    for row in results+actions:row['viable']=labels[row['action']]
    print('viable',sorted(i for i,v in labels.items()if v))
    for tag in policies:
        print(tag,[r['action'] for r in results if r['policy']==tag])
    for mask in range(4):
        print(mask,'heads',[(r['action'],r['num'],r['den'])for r in actions if
                         r['mask']==mask and r['depth']==3 and r['prior']==0 and
                         r['bonus']==100 and (r['pile']or r['best'])])
    if dest:
        dest=ROOT/dest
        dest.mkdir(exist_ok=False)
        write(dest/'decisions.csv',results)
        write(dest/'scores.csv',actions)
        details=dict(source=log['source'],observations=log['path'],step=step+1,
                     probe=sha(TOOL),solver=sha(STEER),policy=config,
                     code={name:sha(HERE/name)for name in ('focus_draw.py','probe_draw.cpp',
                          'gpu/double_draw.hpp','gpu/flow.hpp')})
        (dest/'config.json').write_text(json.dumps(details,indent=2)+'\n')


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    import sys
    run(*sys.argv[1:])
