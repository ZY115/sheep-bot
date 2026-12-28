"""Audit archived synthetic matches and recompute all comparisons without the simulator."""
from collections import Counter
import csv
import gzip
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import statistics

HERE=Path(__file__).resolve().parent
ARCHIVE=HERE/'results'
ROOT=HERE.parents[1]


def read(name):
    return list(csv.DictReader(io.StringIO(gzip.decompress((ARCHIVE/(name+'.csv.gz')).read_bytes()).decode())))


def table(pair):
    left,right=pair
    wins=sum(int(x['win']) for x in right)
    net=[int(b['win'])-int(a['win']) for a,b in zip(left,right,strict=True)]
    n=len(net)
    up=net.count(1)
    down=net.count(-1)
    diff=sum(net)/n
    half=1.96*statistics.stdev(net)/math.sqrt(n)
    d=up+down
    p=min(1.,2*sum(math.comb(d,i) for i in range(min(up,down)+1))/(1<<d))
    return dict(wins=wins,recovered=up,lost=down,net=sum(net),pp=round(diff*100,4),
                lower=round(100*(diff-half),4),upper=round(100*(diff+half),4),p=float(f"{p:.6g}"))


def brief(rows):
    return dict(win=sum(int(x['win']) for x in rows),
                used=dict(Counter(''.join(x['order'] for x in rows))),
                dry=dict(Counter(''.join(x['dry'] for x in rows))),
                none=sum(not x['order'] for x in rows),
                left=round(statistics.mean(int(x['left']) for x in rows),4),
                edits=dict(Counter(t.split('.')[-1] for x in rows for t in x['edits'].split())),
                roots=sum(int(x['roots']) for x in rows),both=sum(int(x['both']) for x in rows),
                evaluations=sum(int(x['nodes']) for x in rows),depth=max(int(x['deep']) for x in rows))


def verify():
    assert __debug__
    index=json.loads((ARCHIVE/'index.json').read_text())
    for name,h in index['files'].items():
        assert sha256((ARCHIVE/name).read_bytes()).hexdigest()==h,name
    assert sha256((HERE/'model/value.bin').read_bytes()).hexdigest()==index['value']
    seeds=set()
    decks=set()
    for name,(start,num) in {'train':(1822010000,3200),'dev':(1822020000,320),'check':(1822030000,1600)}.items():
        manifest=read(name)
        assert len(manifest)==num and set(Counter(r['group'] for r in manifest).values())=={num//10}
        assert {int(r['seed']) for r in manifest}==set(range(start,start+num))
        for r in manifest:
            assert r['seed'] not in seeds and r['sha256'] not in decks
            seeds.add(r['seed']);decks.add(r['sha256'])
    extra=json.loads((ARCHIVE/'supplement.json').read_text())
    assert extra['original']==sha256((ARCHIVE/'index.json').read_bytes()).hexdigest()
    assert extra['supplementary'] is True
    assert set(extra['files'])=={k+t for k in extra['arms'] for t in ('.csv.gz','.json')}
    assert set(extra['arms'])=={'bare','stockM','stockU','stockS','stockMU','stockMS','stockUS','stockMUS'}
    for name,h in extra['files'].items():
        assert sha256((ARCHIVE/name).read_bytes()).hexdigest()==h,name
    results={}
    for name in index['arms']+extra['arms']:
        meta=json.loads((ARCHIVE/(name+'.json')).read_text())
        assert meta['head']==index['commit'] and meta['backend']==index['backend']
        assert meta['jobs']==16 and meta['threads']==1 and meta['rollouts']==240 and meta['millis']==0
        assert meta['args']['budget']==240 and meta['args']['dataset']=='check'
        assert meta['manifest']==sha256(gzip.decompress((ARCHIVE/'check.csv.gz').read_bytes())).hexdigest()
        for path,h in meta['files'].items():
            digest=(index['library'] if path=='out/joint/search.dll' else
                    index['value'] if path=='out/joint/critic/value.bin' else sha256((ROOT/path).read_bytes()).hexdigest())
            assert h==digest,path
        supplement=name in extra['arms']
        if supplement:
            assert meta['supplementary'] is True and meta['parent']==index['commit']
            assert meta['args']['name']==name and not meta['args']['revival']
            assert meta['args']['mode']==('bare' if name=='bare' else 'carry')
            allowed='' if name=='bare' else name.removeprefix('stock')
            assert meta['args'].get('stock','')==allowed
        rows=read(name)
        assert len(rows)==1600
        for r,m in zip(rows,manifest,strict=True):
            assert all(r[k]==m[k] for k in ('case','group','n'))
            assert 0<=int(r['left'])<=int(r['n']) and int(r['left'])%3==0 and int(r['win'])==int(r['left']=='0')
            assert 0<=int(r['nodes'])<=int(r['roots'])*240
            assert len(r['path'])==64 and int(r['path'],16)>=0
            if supplement:
                used=r.get('order','')
                assert len(set(used))==len(used) and set(used)<=set(allowed)
                continue
            used=r['order']
            assert len(set(used))==len(used) and set(used)<=set('MUSR' if meta['args']['revival'] else 'MUS')
            assert set(r['dry'])<=set(used)
            assert 0<=int(r['both'])<=int(r['roots'])
            assert len(r['edits'].split())==int(r['changed'])
            if meta['args']['mode'] in ('carry','old'):assert not int(r['changed'])
        results[name]=rows
        if not supplement:print(name,brief(rows))
        else:print(name,sum(int(r['win']) for r in rows))
    with (ARCHIVE/'divergence.csv').open() as f:
        cases=list(csv.DictReader(f))
    for suffix in ['A','R']:
        audit=[r for r in cases if r['set']==suffix]
        pair=zip(results['proxy'+suffix],results['joint'+suffix],strict=True)
        diff={x['case']:int(y['win'])-int(x['win']) for x,y in pair if x['win']!=y['win']}
        assert len(diff)==len(audit) and diff=={r['case']:int(r['delta']) for r in audit}
        for row in audit:
            changes=results['joint'+suffix][int(row['case'])]['edits'].split()
            assert changes[0].split('.')[0]==row['step']
            assert 0<int(row['nodes'])<=240 and float(row['new_score'])>=float(row['score'])
        print(suffix,'first edit when outcome changed',
              Counter((r['base'][0]+r['joint'][0],int(r['delta'])) for r in audit))
    for a,b in index['comparisons']:
        print(a,'to',b,table((results[a],results[b])))
        print('net by group',dict(sorted((g,sum(int(y['win'])-int(x['win']) for x,y in
              zip(results[a],results[b]) if x['group']==g)) for g in {r['group'] for r in manifest})))

    for x,y in zip(results['stockMUS'],results['proxyA'],strict=True):
        assert all(y[k]==v for k,v in x.items())
    for a,b in [('bare',k) for k in index['arms']+extra['arms'] if k!='bare']+[
            ('stockM','stockMS'),('stockM','stockMU'),('stockMS','proxyA'),('stockMU','proxyA'),
            ('stockUS','proxyA'),('lastA','lastR'),('proxyA','proxyR'),('jointA','jointR')]:
        print(a,'to',b,table((results[a],results[b])))
    for x,y,z in zip(results['bare'],results['proxyA'],results['proxyR'],strict=True):
        if x['win']=='1':assert x['path']==y['path'] and y['win']=='1'
        if y['win']=='1':assert y['path']==z['path'] and z['win']=='1'
    for lo,hi in [(0,30),(30,60),(60,90),(90,120),(120,150),(150,math.inf)]:
        ids=[i for i,x in enumerate(results['bare']) if lo<int(x['left'])<=hi]
        print('bare losses in',lo,hi,len(ids),'rescued',
              [sum(int(results[k][i]['win']) for i in ids) for k in ['proxyA','proxyR']])


if __name__=='__main__':
    verify()
