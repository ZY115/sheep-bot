"""Keep the accepted taps and compatible suffix certificates as numeric data.
No complete hidden deal, camera capture or label features are exported here.
"""
import argparse
import csv
from collections import Counter,defaultdict
import gzip
import hashlib
import io
import json
from itertools import groupby
import shutil

from run import indexed,rows,BASE,sha
from diagnose import check_path
from record import ROOT,write,pack
from direct_report import TRACE,POLICY,PILOT

DEST=ROOT/'35-boundaries'


def archive():
    orig=BASE/'final-direct'
    DEST.mkdir(exist_ok=False)
    for name in ['branch.json','boundary.csv','distance.csv','positions.csv','rescues.csv','options.csv.gz']:
        shutil.copyfile(orig/name,DEST/name)
    game=indexed(TRACE/'trace.csv')
    table=indexed(orig/'boundary.csv')
    proof=[]
    for i,r in sorted(game.items()):
        taps=[q['judge'] for q in rows(TRACE/f'{i}.taps.csv')]
        k=int(table[i]['lo']) if i in table else len(taps)
        witness=taps if i not in table else []
        if i in table and k>=0:
            witness=(BASE/table[i]['source']/f'{i}.witness').read_text().split()
        assert k<0 or taps[:k]==witness[:k]
        proof.append(dict(case=i,n=r['n'],path=r['path'],steps=r['steps'],win=r['win'],lo=k,
                       prefix=' '.join(taps),suffix=' '.join(witness[k:]) if k>=0 else ''))
    tmp=orig/'proof.csv'
    write(tmp,proof);pack(tmp,DEST/'proof.csv.gz')
    meta=json.loads((DEST/'branch.json').read_text())
    refs=dict(sha256={k:v for k,v in meta['sha256'].items()},
              policy=json.loads((POLICY/'meta.json').read_text()),
              proof=sha(tmp),settings=[dict(tag='direct-beam',budget=24000,edge=24,beam=48),
                                       dict(tag='direct-deep',budget=160000,edge=64,beam=192)])
    (DEST/'versions.json').write_text(json.dumps(refs,indent=2,sort_keys=True)+'\n')


def check():
    settings=json.loads((DEST/'versions.json').read_text())
    labels=indexed(DEST/'boundary.csv')
    expected=indexed(PILOT/'manifest.csv')
    assert sha(PILOT/'manifest.csv')==settings['policy']['manifest']
    data=gzip.decompress((DEST/'proof.csv.gz').read_bytes())
    assert hashlib.sha256(data).hexdigest()==settings['proof']
    seen=set()
    for row in csv.DictReader(io.StringIO(data.decode())):
        i=int(row['case']);k=int(row['lo'])
        assert i not in seen and (i in labels)==(row['win']=='0')
        seen.add(i)
        file=PILOT/f'{i}.txt'
        assert sha(file)==expected[i]['sha256']
        cells=[tuple(map(int,line.split())) for line in file.read_text().splitlines()]
        actual=list(map(int,row['prefix'].split()))
        witness=list(map(int,row['suffix'].split()))
        assert len(cells)==int(row['n']) and len(actual)==int(row['steps'])
        path=0
        for tap in actual:path=(path*0x9e3779b97f4a7c15+tap+1)&((1<<64)-1)
        assert str(path)==row['path']
        check_path(cells,actual,i not in labels)
        if i in labels:
            assert k==int(labels[i]['lo'])<int(labels[i]['hi'])
            if k>=0:check_path(cells,actual[:k]+witness,True)
    assert seen==expected.keys()
    options=gzip.decompress((DEST/'options.csv.gz').read_bytes())
    assert hashlib.sha256(options).hexdigest()==json.loads((DEST/'branch.json').read_text())['choices']
    by_case=defaultdict(list)
    totals=defaultdict(Counter)
    reads=csv.DictReader(io.StringIO(options.decode()))
    positions=iter(rows(DEST/'positions.csv'))
    for key,batch in groupby(reads,lambda r:(int(r['case']),int(r['after']))):
        i,at=key
        r=next(positions)
        opt=list(batch)
        d=int(r['distance']);q=labels[i]
        assert q['status']=='lost' and int(q['lo'])==at+d
        assert int(r['case'])==i and int(r['after'])==at and len(opt)==int(r['choices'])
        assert opt[0]['win']=='0' and int(opt[0]['label'])==int(d>0)
        win=[int(a['rank']) for a in opt if a['win']=='1']
        assert len(win)==int(r['wins']) and min(win,default=0)==int(r['rank'])
        assert sum(int(a['label'])==1 for a in opt)==int(r['live'])
        assert sum(int(a['label'])==-1 for a in opt)==int(r['unknown'])
        for limit,name in [(2,'second'),(3,'top3'),(5,'top5'),(8,'top8')]:
            assert int(r[name])==int(any(z<=limit for z in win))
        assert bool(win)==bool(int(r['rescued']))
        by_case[i].append((d,bool(win)))
        totals[d].update({key:int(r[key]) for key in ('choices','live','unknown','wins','rescued','second',
                                                     'top3','top5','top8','complete')})
        totals[d]['positions']+=1
    assert next(positions,None) is None
    assert set(by_case)=={i for i,r in labels.items() if r['status']=='lost'}
    assert all(sum(x==0 for x,y in ds)==1 for ds in by_case.values())
    for r in rows(DEST/'distance.csv'):
        d=int(r['distance'])
        assert int(r['cumulative'])==sum(any(x<=d and y for x,y in ds) for ds in by_case.values())
        assert all(int(r[k])==v for k,v in totals[d].items())
    print(len(seen),'traces',len(by_case),'boundaries',len(labels)-len(by_case),'unresolved',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--archive',action='store_true')
    if p.parse_args().archive:archive()
    check()
