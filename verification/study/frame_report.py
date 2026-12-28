"""Audit paired blind one-move effects from anonymous CSVs with the standard library."""
import argparse
from collections import Counter
import csv
import gzip
import io
import math
from pathlib import Path


def estimate(rows,n,axis='all',name='all'):
    # Influence calculation for a ratio of totals, clustered by deal.
    count=[0]*n
    low=[0]*n
    high=[0]*n
    status=Counter()
    for r in rows:
        i=int(r['case'])
        assert 0<=i<n
        count[i]+=1
        u,v=int(r['stock']),int(r['selected'])
        assert u in (-1,0,1)and v in (-1,0,1)
        if int(r['equal']):
            assert r['mapping']=='ok'and u==v==-1
            status['same']+=1
            continue
        if r['mapping']!='ok':
            assert u==v==-1
            status['unmapped']+=1
        # Each unproven indicator is allowed to range over 0..1. Never
        # count a search cap as failure. Equal choices always have zero gap.
        low[i]+=int(v==1)-int(u!=0)
        high[i]+=int(v!=0)-int(u==1)
        if min(u,v)<0:status['unresolved']+=1
        elif u==v:status['both_live'if u else 'both_dead']+=1
        elif v:status['gained']+=1
        else:status['lost']+=1
    m=len(rows)
    def bounds(totals):
        point=sum(totals)/m
        se=math.sqrt(n/(n-1)*sum((y-point*x)**2 for x,y in zip(count,totals)))/m
        return point*100,se*100
    lo,se_lo=bounds(low)
    hi,se_hi=bounds(high)
    assert lo<=hi and m==sum(x for k,x in status.items()if k!='unmapped')
    fields=['same','gained','lost','both_live','both_dead','unresolved','unmapped']
    return dict(axis=axis,name=name,deals=n,represented=sum(c>0 for c in count),screens=m,
                **{k:status[k]for k in fields},floor=lo,ceiling=hi,
                lower=max(-100.,lo-1.96*se_lo),upper=min(100.,hi+1.96*se_hi))


def scores(table,n):
    keys=set()
    for r in table:
        t=int(r['step'])
        assert r['arm']in ('stock','selected')
        assert 30<=t<240 and int(r['window'])==t//30*30
        assert 2<=int(r['tray'])<=5 and int(r['visible'])>=2
        assert r['pressure']==('high'if int(r['tray'])==5 else'medium')
        assert len(r['digest'])==64
        key=(int(r['case']),r['arm'],int(r['window']),r['pressure'])
        assert key not in keys
        keys.add(key)
    result=[estimate(table,n)]
    for axis in ('arm','pressure','window','group','condition'):
        for label in sorted(set(r[axis]for r in table),key=lambda k:int(k)if axis=='window'else k):
            cases=[r for r in table if r[axis]==label]
            # Use the full list of deals for the ratio, including zero
            # counts at milestones never reached. Subgroups are descriptive.
            result.append(estimate(cases,n,axis,label))
    return result


def read(path):
    raw=path.read_bytes()if path.exists()else gzip.decompress(path.with_suffix('.csv.gz').read_bytes())
    return list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Use assertions')
    cli=argparse.ArgumentParser()
    cli.add_argument('directory',type=Path)
    cli.add_argument('--smoke',action='store_true')
    a=cli.parse_args()
    table=read(a.directory/'frames.csv')
    ref=read(a.directory/'effects.csv')
    results=scores(table,8 if a.smoke else 480)
    assert len(ref)==len(results)
    for u,v in zip(ref,results):
        assert u.keys()==v.keys()
        for field,value in v.items():
            if isinstance(value,float):assert abs(float(u[field])-value)<1.e-9
            else:assert u[field]==str(value)
    print(results[0])
