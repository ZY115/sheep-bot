"""P2. Separate the count shown after the decision from all action choices."""
import argparse
from collections import defaultdict,Counter
from itertools import groupby,zip_longest
import csv
import json
from pathlib import Path
from run import BASE,rows,indexed,sha
from record import write


def observe(folder,case):
    counts=rows(folder/f'{case}.prior.csv')
    with (folder/f'{case}.roots.csv').open(newline='') as f:
        frames=groupby(csv.DictReader(f),key=lambda r:r['after'])
        for r,(at,frame) in zip_longest(counts,frames):
            first=next(frame)
            assert first['round']=='0' and at==r['after'] and r['view']==first['view']
            assert abs(float(first['mean'])-float(r['raw']))<1e-4
            assert int(r['draws'])==int(first['worlds'])>0
            assert float(r['lo'])<=float(r['median'])<=float(r['hi'])
            yield r,first


def collect(folder,ref,follow):
    games=indexed(folder/'games.csv')
    manifest=indexed(BASE/'dev/manifest.csv')
    assert games.keys()==manifest.keys() and len(games)==320
    buckets=defaultdict(Counter)
    by_case=[]
    for case in sorted(games):
        game=games[case]
        n=int(game['n'])
        assert n==int(manifest[case]['n'])
        match=iter(observe(ref,case)) if follow and ref!=folder else None
        num=Counter()
        visits=0
        for r,first in observe(folder,case):
            at=int(r['after'])
            assert 0<=at<n
            stage=('start','middle','late')[at*3//n]
            truth=n-at
            raw=float(r['raw'])-truth
            shown=float(r['shown'])-truth
            lo,mid,hi=(float(r[k]) for k in ('lo','median','hi'))
            towers=int(r['towers'])
            deep=int(r['deep'])
            d=Counter(views=1,left=truth,raw_error=raw,raw_absolute=abs(raw),
                      display_error=shown,display_absolute=abs(shown),p50_absolute=abs(mid-truth),
                      covered=int(lo<=truth<=hi),below=int(truth<lo),above=int(truth>hi),
                      width=hi-lo,draws=int(r['draws']),tail_sum=float(r['avg_tail'])*towers,
                      tails=towers,boundary=int(r['limit']),warm=int(r['warm']))
            if follow:
                a,f=next(match) if match else (r,first)
                assert all(r[k]==a[k] for k in ('view','after'))
                d.update(top_changed=int(first['top']!=f['top']),
                         action_changed=int(first['final']!=f['final']),
                         layout_changed=int(first['layout']!=f['layout']),
                         raw_absolute_diff=abs(raw)-abs(float(a['raw'])-truth),
                         display_absolute_diff=abs(shown)-abs(float(a['shown'])-truth))
            for key in ['all',stage,'mode_'+r['mode'],'warm_'+r['warm'],
                        'depth_'+('0_9' if deep<10 else '10_17' if deep<18 else '18_up'),
                        'n_'+('small' if n<240 else 'medium' if n<=264 else 'large'),
                        'group_'+manifest[case]['group']]:
                buckets[key].update(d)
            visits+=1
            num.update(d)
        assert visits==int(game['looks']) and (not match or next(match,None) is None)
        by_case.append(dict(arm=folder.name,case=case,**num))
    agg=[]
    for group,d in sorted(buckets.items()):
        n=d['views']
        values={k:round(v/(max(1,d['tails']) if k in ('tail_sum','boundary') else n),6)
                for k,v in d.items() if k not in ('tails','views')}
        agg.append(dict(arm=folder.name,group=group,views=n,**values))
    return agg,by_case


def main(a):
    a.dest.mkdir(exist_ok=True,parents=True)
    agg=[];details=[];files={}
    for name in a.arm:
        path=BASE/name
        m=json.loads((path/'meta.json').read_text())
        assert sha(path/'games.csv')==m['results']
        fixed=m['parameters'].get('STUDY_FOLLOW')
        assert not fixed or fixed=='out/study/rootA'
        groups,cases=collect(path,BASE/a.ref,bool(fixed) or name==a.ref)
        main=next(r for r in groups if r['group']=='all')
        print(name,main['views'],main['raw_absolute'],main['display_absolute'],main['covered'],
              main.get('action_changed','free'),flush=True)
        agg+=groups
        details+=cases
        files[name]=m
    for target,lines in (('totals',agg),('cases',details)):
        keys=dict.fromkeys((k for r in lines for k in r),'')
        write(a.dest/('priors-'+target+'.csv'),[keys|r for r in lines])
    (a.dest/'priors.json').write_text(json.dumps(files,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dest',type=Path)
    p.add_argument('arm',nargs='+')
    p.add_argument('--ref',default='tower1original')
    main(p.parse_args())
