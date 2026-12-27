"""Prequential scores on common actions with game/layout-clustered errors."""
import argparse
from collections import defaultdict,Counter
import csv
import json
import math
from pathlib import Path
from run import BASE,sha,indexed
from record import write,pack

BUCKETS=['all','pile','bright','pair','pressure']
PROPERTIES=['n','right','log','brier','third','mass','error']
FIELDS=['case','win','steps','queries','available','distinct','found','changed']
FORECASTS=['uniform','existing','inventory','mod3','layer','window','walk',
           'mirror','region','pair','static','online']
SUMKEYS=['win','steps','queries','available','distinct','found','changed']+[x+'_'+k for x in BUCKETS for k in PROPERTIES]
MATCHKEYS=['win','steps','queries','available','distinct']+[b+'_'+k for b in BUCKETS for k in ('n','third')]


def ratio_diff(blocks):
    """Cluster sandwich for paired per-opportunity differences.

    A cluster contains every frame of one game, and every variant of a
    common geometry for the six-fold pressure panel. Zeros stay in.
    """
    n=len(blocks)
    total=sum(u for d,u in blocks.values())
    if total<=0 or n<2:return ('','','')
    rate=sum(d for d,u in blocks.values())/total
    meat=sum((d-u*rate)**2 for d,u in blocks.values())
    width=1.96*math.sqrt(n/(n-1)*meat)/total
    return tuple(round(x,8) for x in (rate,rate-width,rate+width))


def collect(file,source,reference=None):
    configurations=defaultdict(dict)
    with file.open() as f:
        for r in csv.DictReader(f):
            i=int(r['case']);model=r.pop('model')
            assert i in source and i not in configurations[model]
            z={k:(float(v) if k.rsplit('_',1)[-1] in ('log','brier','mass','error') else int(v)) for k,v in r.items()}
            assert all(math.isfinite(y) and y>=0 for y in z.values())
            assert z['steps']<=int(source[i]['n']) and z['win']==int(z['steps']==int(source[i]['n']))
            if reference:assert all(z[k]==int(reference[i][k]) for k in ('win','steps'))
            assert z['found']<=z['available']<=z['queries'] and z['distinct']<=z['available']
            assert z['changed']<=z['queries']
            assert z['pressure_n']<=z['pair_n']<=z['bright_n']<=z['all_n']<int(source[i]['n'])
            assert z['pile_n']<=z['all_n']
            for b in BUCKETS:
                assert z[b+'_right']<=z[b+'_n'] and z[b+'_third']<=z[b+'_n']
            configurations[model][i]=z
    assert set(FORECASTS)<=configurations.keys()
    for model,games in configurations.items():
        assert games.keys()==source.keys()
        for i,z in games.items():
            assert all(configurations['existing'][i][k]==z[k] for k in MATCHKEYS)
    return configurations


def summarize(dest,dataset,handle,reference=None):
    inputs=BASE/dataset/'manifest.csv'
    source=indexed(inputs)
    file=BASE/(handle+'-'+dataset+'.csv')
    lookup=indexed(BASE/reference/'games.csv') if reference else None
    data=collect(file,source,lookup)
    bins=defaultdict(list)
    for i,m in source.items():
        bins['total'].append(i)
        bins['group_'+m['group']].append(i)
        if 'panel' in m:
            bins['shape_'+m['shape']].append(i)
            bins['noise_'+m['noise']].append(i)
    scores=[];contrasts=[]
    for group,cases in bins.items():
        for name,d in data.items():
            total=Counter()
            for i in cases:total.update(d[i])
            out=dict(dataset=dataset,group=group,model=name,cases=len(cases),**{k:total[k] for k in SUMKEYS})
            scores.append(out)
            def compare(target,den,baseline='existing'):
                by=defaultdict(lambda:[0,0])
                for i in cases:
                    unit=source[i].get('panel',i)
                    row=by[unit]
                    row[0]+=d[i][target]-data[baseline][i][target]
                    row[1]+=d[i][den]
                diff,lo,hi=ratio_diff(by)
                rate=round(total[target]/total[den],8) if total[den] else ''
                contrasts.append(dict(dataset=dataset,group=group,model=name,ref=baseline,
                                    outcome=target,denominator=den,count=total[den],clusters=len(by),
                                    rate=rate,delta=diff,low=lo,high=hi))
            for b in BUCKETS:
                for key in ('right','log','brier','error'):compare(b+'_'+key,b+'_n')
            for base in ['existing','uniform','static']:
                compare('found','queries',base);compare('found','available',base)
            if group=='total' and name in ('existing','static','online','pair','learned','combined'):
                print(dataset,name,'all / pile / bright',*[round(100*total[b+'_right']/total[b+'_n'],3)
                      for b in BUCKETS[:3]],'recoveries',total['found'],total['available'],total['queries'],
                      *(contrasts[-6][k] for k in ('delta','low','high')),flush=True)
    if dest:
        dest.mkdir(exist_ok=True,parents=True)
        tag=dest/file.stem
        write(tag.with_suffix('.totals.csv'),scores)
        write(tag.with_suffix('.diff.csv'),contrasts)
        pack(file,tag.with_suffix('.csv.gz'))
        info=dict(dataset=dataset,manifest=sha(inputs),table=sha(file),reference=reference)
        if reference:info.update(reference_sha=sha(BASE/reference/'games.csv'))
        tag.with_suffix('.json').write_text(json.dumps(info,indent=2)+'\n')
    return contrasts


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('datasets',nargs='+')
    p.add_argument('--out',type=Path)
    p.add_argument('--handle',default='forecast')
    p.add_argument('--reference')
    a=p.parse_args()
    for d in a.datasets:summarize(a.out,d,a.handle,a.reference)
