"""Recompute public synthetic phone results from the archived rows alone.

The full replay (including position-by-position legality) is performed by
phone_trial or noisy_trial where the raw, local simulated sessions reside.
This script needs only the Python standard library and anonymous counters.
"""
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import re
import sys

HERE=Path(__file__).resolve().parent
GROUPS='regular mixed random split zones patch othermixed otherrandom islands drift'.split()
LEVELS=('normal','miss','shift','late')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    with path.open(encoding='utf8',newline='')as f:return list(csv.DictReader(f))


def integer(r,key):
    assert re.fullmatch('[0-9]+',r[key]),(key,r[key])
    return int(r[key])


def check(row,expected):
    assert set(row)==set(expected),(row.keys(),expected.keys())
    for k,v in expected.items():
        x=row[k]
        assert (x==v if isinstance(v,str)else math.isclose(float(x),v,rel_tol=2.e-12,abs_tol=0)),(k,x,v)


def tallies(rows,noisy):
    def total(k):return sum(integer(r,k)for r in rows)
    count=len(rows)
    accepted=total('accepted')
    result=dict(n=count,wins=total('win'),accepted=accepted,frames=total('frames'),wasted=total('wasted'),
                clicks=total('clicks'),requests=total('requests'),overflow=total('overflow'),
                unsynced=count-total('synchronized'),
                legal_at_stop=sum(r['win']=='0'and int(r['legal'])>0 for r in rows),
                terminal_mismatch=sum((r['device']=='won')!=(r['result']=='won')for r in rows),
                per_100=round(100*total('requests')/max(1,accepted),3))
    if noisy:result.update(dropped=total('dropped'),frames_100=round(100*total('frames')/max(1,accepted),3))
    return result


def paired(a,b):
    assert len(a)==len(b)>1
    ids=[int(r['case'])for r in a]
    assert ids==[int(r['case'])for r in b]
    n=len(a)
    cells=Counter((r['win'],s['win'])for r,s in zip(a,b))
    good=cells['0','1']
    bad=cells['1','0']
    m=good+bad
    # Evaluate the binomial tail with a recurrence, independent of run.pair.
    term=tail=1
    for k in range(1,min(good,bad)+1):
        term=term*(m-k+1)//k
        tail+=term
    delta=(good-bad)/n
    error=math.sqrt((m-n*delta*delta)/(n*(n-1)))
    return dict(gained=good,lost=bad,delta_pp=round(100*delta,3),
                p=min(1,2*tail/(2**m)),paths_changed=sum(x['path']!=y['path']for x,y in zip(a,b)),
                low=round(100*(delta-1.96*error),3),high=round(100*(delta+1.96*error),3))


def verify(root):
    noise=(root/'noise-design.json').is_file()
    plan=(root/'noise-design.json')if noise else HERE/'glass-design.json'
    d=json.loads(plan.read_text(encoding='utf8'))
    assert d['manifest']==digest(root/'manifest.csv')
    assert d['build']==digest(root/'observe.json')
    assert d['exe']==json.loads((root/'observe.json').read_text())['exe']
    count=d['n']
    assert count==(480 if noise else 320)
    manifest=load(root/'manifest.csv')
    cases={int(r['case']):r for r in manifest}
    arms=d['arms'if noise else 'order']
    assert arms==(['stock','selected','sparse']if noise else
                  ['stock','safe7q','savepay50v1','stream2c200a1'])
    assert len(manifest)==len(cases)==len({r['sha256']for r in manifest})==count
    assert {int(r['seed'])for r in manifest}==set(range(d['seed'],d['seed']+count))
    assert Counter(r['group']for r in manifest)==Counter({g:count//10 for g in GROUPS})
    data={arm:{}for arm in arms}
    schedule={}
    used=Counter()
    for i in range(count):
        g=cases[i]['group']
        schedule[i]=(LEVELS[(used[g]+GROUPS.index(g))%4],15365711993+1000003*i)
        used[g]+=1
    if noise:
        assert hashlib.sha256(json.dumps(schedule,sort_keys=True).encode()).hexdigest()==d['schedule']
    for r in load(root/'trials.csv'):
        arm=r['arm']
        i=int(r['case'])
        assert i not in data[arm]
        assert all(r[k]==cases[i][k]for k in ('group','n'))
        assert re.fullmatch('[0-9a-f]{64}',r['path'])
        data[arm][i]=r
        def value(k):return integer(r,k)
        assert value('accepted')+value('remaining')==value('n')
        assert value('clicks')==value('accepted')+value('wasted')
        assert value('accepted')%3==value('bar')%3 and value('bar')<=value('peak')<=7
        assert value('synchronized')==(value('steps')==value('accepted'))
        assert value('searches')<=value('requests') and value('frames')>0
        assert (r['device']=='won')==(value('remaining')==value('bar')==0)
        assert value('win')==bool(r['device']==r['result']=='won'and value('synchronized')and not value('overflow'))
        if noise:
            condition,seed=schedule[i]
            assert r['design']==digest(plan) and r['condition']==condition
            assert value('accepted')<=value('rng_count')<=value('clicks')
            rng=random.Random(seed)
            rate=d['conditions'][condition]['drop']
            assert value('dropped')==sum(rng.random()<rate for _ in range(value('rng_count')))
            assert value('dropped')<=value('wasted')
    assert all(set(d)==set(range(count))for d in data.values())
    def select(arm,axis='all',level='all'):
        rows=[data[arm][i]for i in range(count)]
        return rows if axis=='all'else [r for r in rows if r[axis]==level]
    pairs=load(root/'pairs.csv')
    if not noise:
        groups=load(root/'families.csv')
        assert len(groups)==len(arms)*10 and len(pairs)==len(arms)
        for row,(arm,g)in zip(groups,[(a,g)for a in arms for g in GROUPS]):
            check(row,dict(arm=arm,group=g,**tallies(select(arm,'group',g),False)))
        for row,arm in zip(pairs,arms):
            check(row,dict(arm=arm,**tallies(select(arm),False),**paired(select('stock'),select(arm))))
    else:
        table=load(root/'summary.csv')
        contrasts=[('stock','selected'),('selected','sparse'),('stock','sparse')]
        axes=[('all','all')]+[('condition',v)for v in LEVELS]+[('group',g)for g in GROUPS]
        assert len(pairs)==len(table)==3*len(axes)
        for j,(axis,level)in enumerate(axes):
            for k,arm in enumerate(arms):
                check(table[3*j+k],dict(axis=axis,level=level,arm=arm,**tallies(select(arm,axis,level),True)))
            for k,(old,new)in enumerate(contrasts):
                a,b=[select(arm,axis,level)for arm in (old,new)]
                change=[int(y['frames'])-int(x['frames'])for x,y in zip(a,b)]
                matched=sum(z for x,y,z in zip(a,b,change)if x['path']==y['path'])
                check(pairs[3*j+k],dict(axis=axis,level=level,reference=old,arm=new,n=len(a),
                                        **paired(a,b),frames=sum(change),matched_frames=matched))
    print(root.name,'verified',count*len(arms),'trials,',len(pairs),'comparisons')
    for arm in arms:
        rows=select(arm)
        agreement=[r for r,s in zip(rows,select('stock'))if r['win']==s['win']=='1']
        print(arm,'wins',sum(int(r['win'])for r in rows),'search requests',sum(int(r['searches'])for r in rows),
              'both won',len(agreement),'frames in common wins',
              sum(int(data['stock'][int(r['case'])]['frames'])for r in agreement),
              sum(int(r['frames'])for r in agreement))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks required')
    for folder in sys.argv[1:]or[HERE/'results/163-phone']:verify(Path(folder))
