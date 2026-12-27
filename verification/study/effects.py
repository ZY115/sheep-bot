"""Matched factorial comparisons of the three public interventions.

Compute within one deal first. The four backgrounds per toggle and two
tapping schedules on that deal are not independent trials. Timing, replay
truth and face labels never enter this analysis.
"""
import argparse
from collections import Counter
from itertools import permutations,product
import math
import statistics
from record import ROOT,readset,write
from run import pair,BASE,indexed,sha
from rounds import ARMS

FIELDS={1:'TIGHT TIGHT_FLAGS TIGHT_MARGIN COMPLETE MAINTAIN PROLONG',
        2:'DRAW DRAW_FLAGS DRAW_FROM DRAW_MARGIN DRAW_BONUS',
        4:'RESERVE RESERVE_FLAGS RESERVE_READY'}
TAGS={1:'tight',2:'draw',4:'reserve'}
ORDERS=list(permutations(TAGS))


def coefficient(outcomes,subset):
    """Numerator of the average finite difference in the selected bits."""
    degree=subset.bit_count()
    return sum(v*(-1)**(degree-(i&subset).bit_count()) for i,v in enumerate(outcomes))


def allocation(outcomes,bit):
    # Add the rules in all six possible orders and credit the change when
    # the rule of interest enters. Keep the numerator as an exact integer.
    def increment(order):
        mask=sum(order[:order.index(bit)])
        return outcomes[mask|bit]-outcomes[mask]
    return sum(increment(order)for order in ORDERS)


def stats(data,scale):
    mean=100*statistics.mean(data)/scale
    error=100*statistics.stdev(data)/scale/math.sqrt(len(data))
    return dict(n=len(data),denominator=scale,positive=sum(x>0 for x in data),
                negative=sum(x<0 for x in data),numerator=sum(data),
                delta_pp=mean,se_pp=error,low=mean-1.96*error,high=mean+1.96*error)


def effects(schedule,subset,outcomes):
    rows=[]
    for s in range(1,8):
        tag='+'.join(t for bit,t in TAGS.items()if bit&s)
        d=[coefficient(y,s) for y in outcomes]
        rows.append(dict(schedule=schedule,group=subset,method='difference',rules=tag,
                         **stats(d,8>>s.bit_count())))
    amounts={bit:[allocation(y,bit)for y in outcomes]for bit in TAGS}
    for k,y in enumerate(outcomes):assert sum(v[k]for v in amounts.values())==6*(y[7]-y[0])
    for bit,tag in TAGS.items():
        rows.append(dict(schedule=schedule,group=subset,method='order_average',rules=tag,
                         **stats(amounts[bit],6)))
    rows.append(dict(schedule=schedule,group=subset,method='total',rules='all',
                     **stats([y[7]-y[0]for y in outcomes],1)))
    return rows


def self_test():
    count=0
    for y in product(range(2),repeat=8):
        credits={j:allocation(y,j) for j in TAGS}
        assert sum(credits.values())==6*(y[7]-y[0])
        for bit in TAGS:
            assert coefficient(y,bit)==sum(y[i|bit]-y[i]for i in range(8)if not i&bit)
            # The only two other rules precede this one in two orders;
            # either one alone precedes it in one order.
            a,b=[j for j in TAGS if j!=bit]
            assert credits[bit]==2*(y[bit]-y[0]+y[7]-y[7-bit])+y[a|bit]-y[a]+y[b|bit]-y[b]
        for a,b in [(1,2),(1,4),(2,4)]:
            assert coefficient(y,a+b)==sum(y[i+a+b]+y[i]-y[i+a]-y[i+b]for i in (0,7-a-b))
        assert coefficient(y,7)==y[7]-y[3]-y[5]-y[6]+y[1]+y[2]+y[4]-y[0]
        count+=1
    print(count,'binary response profiles checked')


def reduced(data):
    return {i:{k:r[k]for k in ('win','n','path','steps','looks')}for i,r in data.items()}


def compare(s,tag,lo,hi,a,b):
    r=pair(a,b)
    lower,upper=r.pop('ci95_pp')
    return dict(schedule=s,rule=tag,before=lo,after=hi,
                old=sum(int(x['win'])for x in a.values()),
                new=sum(int(x['win'])for x in b.values()),**r,lower=lower,upper=upper)


def run(dest,folders,controls):
    cases=indexed(BASE/'screen16'/'manifest.csv')
    assert len(cases)==16000 and set(cases)==set(range(len(cases)))
    assert set(Counter(r['group']for r in cases.values()).values())=={1600}
    groups=sorted(set(r['group']for r in cases.values()))
    results=[]; direct=[]; replay=[]; configs=set()
    cube={}
    for mode,source in folders.items():
        complete=ARMS[mode+'4v48r0']
        rows=[]
        for j in range(8):
            name=f'split{mode}{j}'
            target=complete.copy()
            for bit,keys in FIELDS.items():
                if not j&bit:
                    for key in keys.split():target.pop(key)
            assert ARMS[name]==target
            _,m,d=readset(source+'/'+name)
            assert m['dataset']=='screen16' and set(d)==set(cases)
            configs.add((m['exe'],m['build'],m['manifest'],m['ids']))
            assert m['ids']==sha(BASE/'screen16'/'all.ids')
            p=m['parameters']
            if j==0:fixed={k:v for k,v in p.items()if not k.startswith('STUDY_') and k!='JOBS'}
            assert {k:v for k,v in p.items()if k!='JOBS'}==dict(fixed,**{
                ('STUDY_'+k if k!='GUARD' else k):v for k,v in target.items()})
            rows.append(reduced(d))
        for bit,tag in TAGS.items():
            for lo in range(8):
                if not lo&bit:direct.append(compare(mode,tag,lo,lo+bit,rows[lo],rows[lo+bit]))
        for j in range(1,8):direct.append(compare(mode,'vs_none',0,j,rows[0],rows[j]))
        ctl=controls+'/'+mode+'4v48r0'
        other=reduced(readset(ctl)[2])
        r=compare(mode,'replica',7,7,other,rows[7])
        r.update(reference=ctl,mismatches=sum(other[i]!=rows[7][i]for i in cases))
        assert not r['mismatches'],r
        replay.append(r)
        cube[mode]=[tuple(int(y[i]['win']) for y in rows)for i in range(len(cases))]
        for g in ['all']+groups:
            arr=[cube[mode][i]for i,x in cases.items()if g=='all'or x['group']==g]
            results.extend(effects(mode,g,arr))
    assert len(configs)==1
    # Sum over both schedules per deal, then divide by two at the very
    # end for the equal-weight average; differences are Resolve minus Focus.
    for name,sign in [('average',1),('resolve-focus',-1)]:
        values=[tuple(u+sign*v for u,v in zip(a,b))for a,b in zip(cube['resolve'],cube['focus'])]
        additional=effects(name,'all',values)
        if name=='average':
            for r in additional:
                for k in ['delta_pp','se_pp','low','high']:r[k]/=2
                r['denominator']*=2
        results.extend(additional)
    files={'margins.csv':results,'direct.csv':direct,'replication.csv':replay}
    assert dest.is_dir() and all(not (dest/f).exists()for f in files)
    for f,r in files.items():write(dest/f,r)
    for r in results:
        if r['group']=='all' and r['method']!='difference':
            print(r['schedule'],r['rules'],*(round(r[k],4)for k in ('delta_pp','low','high')))


if __name__=='__main__':
    if not __debug__:raise ValueError('Assertions required')
    p=argparse.ArgumentParser()
    p.add_argument('archive',nargs='?')
    p.add_argument('--focus',default='screen-aj2')
    p.add_argument('--resolve',default='screen-ak')
    p.add_argument('--control',default='screen-ah')
    a=p.parse_args()
    self_test()
    if a.archive:run(ROOT/a.archive,dict(focus=a.focus,resolve=a.resolve),a.control)
