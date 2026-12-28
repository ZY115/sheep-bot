"""Standard-library verification of the paired synthetic results, without a solver."""
from collections import Counter
import csv
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE/'results/round1'


def rows(name):
    return list(csv.DictReader(gzip.decompress((ARCHIVE/(name+'.csv.gz')).read_bytes()).decode().splitlines()))


def metrics(group):
    used=Counter(''.join(r['order'] for r in group))
    dry=Counter(''.join(r['dry'] for r in group))
    return dict(wins=sum(int(r['win']) for r in group), remaining=statistics.mean(int(r['left']) for r in group),
                total=sum(used.values()), used=dict(used), dry=dict(dry),
                quick=sum(int(r['immediate']) for r in group), early=sum(int(r['early']) for r in group))


def compare(x,y):
    n=len(x)
    assert n==len(y)>1
    changes=[int(b['win'])-int(a['win']) for a,b in zip(x,y,strict=True)]
    good,bad=changes.count(1),changes.count(-1)
    d=good+bad
    mean=(good-bad)/n
    half=1.96*math.sqrt((d/n-mean*mean)/(n-1))
    prob=min(1.,2*sum(math.comb(d,i) for i in range(min(good,bad)+1))/(1<<d))
    return dict(gained=good,lost=bad,net=good-bad,pp=100*mean,lo=100*(mean-half),hi=100*(mean+half),
                p=prob,changed=sum(a['path']!=b['path'] for a,b in zip(x,y,strict=True)))


def verify():
    assert __debug__
    hashes=json.loads((ARCHIVE/'sha256.json').read_text())
    for name,digest in hashes.items():
        assert sha256((ARCHIVE/name).read_bytes()).hexdigest()==digest, name
    manifest=rows('manifest')
    assert len(manifest)==1600==len({r['sha256'] for r in manifest})
    assert {int(r['seed']) for r in manifest}==set(range(1797381321,1797382921))
    assert set(Counter(r['group'] for r in manifest).values())=={160}
    for suffix in ('A','R'):
        groups=[]
        ref=None
        for arm in ('base','plan'):
            name=arm+suffix
            meta=json.loads((ARCHIVE/(name+'.json')).read_text())
            cfg=meta.pop('config')
            assert cfg==dict(arm=arm,count=None,dataset='fresh',jobs=16,name=name,revival=suffix=='R')
            assert meta['sims']==240 and meta['threads']==1 and meta['millis']==0
            assert meta['manifest']==sha256(gzip.decompress((ARCHIVE/'manifest.csv.gz').read_bytes())).hexdigest()
            if ref is None:
                ref=meta
            else:
                assert meta['source'].pop('plan48/inventory.py')
                assert ref==meta
            current=rows(name)
            for r,m in zip(current,manifest,strict=True):
                order=r['order']
                assert all(r[k]==m[k] for k in ('case','group','n'))
                assert len(order)==len(set(order))==int(r['items'])
                assert set(order)<=set("MUSR" if suffix=='R' else "MUS")
                assert set(r['dry'])<=set(order)
                assert 0<=int(r['left'])<=int(r['n']) and int(r['left'])%3==0
                assert int(r['win'])==int(r['left']=='0')
                immediate='U' in order and 'S' in order and order.index('U')<order.index('S')
                assert int(r['immediate'])==int(immediate and 0<=int(r['shuffle'])-int(r['undo'])<=1)
            groups.append(current)
            print(name,metrics(current))
        print(suffix,compare(*groups))
        if suffix=='A':
            primary=groups
        else:
            for single,extra in zip(primary,groups,strict=True):
                assert all(not int(x['win']) or x['path']==y['path'] for x,y in zip(single,extra,strict=True))
    if (ARCHIVE/'guard.csv').exists():
        stamps=json.loads((ARCHIVE/'guard.json').read_text())
        assert stamps['parent']=='planA.json' and stamps['count']==1600
        saved=list(csv.DictReader((ARCHIVE/'guard.csv').read_text().splitlines()))
        ordinary={r['case']:r for r in primary[1]}
        assert len({r['case'] for r in saved})==len(saved)
        for r in saved:
            b=ordinary[r['case']]
            assert b['order'].endswith(r['saved']) and r['saved'] in b['dry']
            assert b['win']=='0' and r['remaining']==b['left']
        print('guard savings',Counter(r['saved'] for r in saved))
    if (ARCHIVE/'swings.csv').exists():
        audit=list(csv.DictReader((ARCHIVE/'swings.csv').read_text().splitlines()))
        for suffix,pair in [('A',primary),('R',groups)]:
            changed={x['case']:int(y['win'])-int(x['win']) for x,y in zip(*pair,strict=True) if x['win']!=y['win']}
            replay=[r for r in audit if r['set']==suffix]
            assert len(replay)==len(changed)
            assert changed=={r['case']:int(r['delta']) for r in replay}
            print(suffix,'first difference',Counter((r['why'],r['delta']) for r in replay))


if __name__=='__main__':
    verify()
