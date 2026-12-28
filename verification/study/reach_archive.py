"""Full-information solvability ledger for the fixed pilot. No solver input.
Use locally generated pilot files to reconstruct and independently replay all
positive paths. Reprove all initially dead starts from raw geometry.
"""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path
import shutil

from record import ROOT, write, pack
from run import BASE, indexed, rows, sha
from diagnose import check_path
from check_cut import cut
from check_regions import components, exhaust

PREVIOUS=ROOT/'35-boundaries'
MANIFEST=BASE/'pilot/manifest.csv'
ARCHIVE=ROOT/'44-reachability'


def originals():
    data=json.loads((PREVIOUS/'versions.json').read_text())
    assert sha(MANIFEST)==data['policy']['manifest']
    src=PREVIOUS/'proof.csv.gz'
    assert hashlib.sha256(gzip.decompress(src.read_bytes())).hexdigest()==data['proof']
    with gzip.open(src,'rt',newline='') as inp:
        records=list(csv.DictReader(inp))
    assert len(records)==len(indexed(MANIFEST))==1600
    return {int(r['case']):r for r in records}


def ledger(source,previous,manifest):
    losses=indexed(PREVIOUS/'boundary.csv')
    extended=indexed(source/'proofs.csv')
    assert len(losses)==734 and set(extended)=={i for i,r in losses.items() if r['status']=='unknown'}
    records=[]
    for i in sorted(manifest):
        a=previous[i]
        n=int(a['n'])
        if i in losses:
            initial=losses[i]
            ext=extended.get(i,initial)
            lo=int(ext['lo'])
            hi=int(ext['hi'])
            assert int(initial['lo'])<=lo<hi<=int(initial['hi'])<=int(a['steps'])
            status='dead' if hi==0 else 'lost' if hi==lo+1 else 'interval'
            pos=ext['source']
            neg=ext.get('cut',initial['source'])
        else:
            status='won'
            lo=n
            hi=''
            pos='played'
            neg=''
        records.append(dict(case=i,group=manifest[i]['group'],n=n,steps=a['steps'],result=status,
                            lo=lo,hi=hi,positive=pos,negative=neg))
    return records


def groups(records):
    counts={}
    for r in records:
        g=r['group']
        counts.setdefault(g,Counter())[r['result']]+=1
    return [dict(group=g,won=c['won'],lost=c['lost'],interval=c['interval'],dead=c['dead'],
                 solvable=c.total()-c['dead']) for g,c in sorted(counts.items())]


def archive(source):
    dest=ARCHIVE
    orig=originals()
    records=ledger(source,orig,indexed(MANIFEST))
    assert all(r['lo']>=0 or r['hi']==0 for r in records)
    additions=[]
    for r in records:
        i=r['case']
        lo=r['lo']
        if lo<=int(orig[i]['lo']):continue
        file=BASE/r['positive']/f'{i}.witness'
        path=file.read_text().split()
        assert path[:lo]==orig[i]['prefix'].split()[:lo] and len(path)==r['n']
        additions.append(dict(case=i,lo=lo,suffix=' '.join(path[lo:])))
    dest.mkdir(exist_ok=False)
    write(dest/'ledger.csv',records)
    write(dest/'groups.csv',groups(records))
    write(source/'additions.csv',additions)
    pack(source/'additions.csv',dest/'additions.csv.gz')
    for key in ('proofs','merges'):
        shutil.copyfile(source/(key+'.csv'),dest/(key+'.csv'))
    shutil.copyfile(BASE/'impossible1.csv',dest/'reverse.csv')
    shutil.copyfile(BASE/'parts.csv',dest/'parts.csv')
    activity={}
    for tag in dict.fromkeys(a['stage'] for a in rows(source/'merges.csv')):
        inp=BASE/tag/('cases.csv' if tag=='direct-wide' else 'bounds.csv')
        data=rows(inp)
        meta=dict(cases=len(data),sha256=sha(inp))
        for k in data[0]:
            if k in ('case','lo','hi','status','source','boundary','n','steps','goal','slots'):continue
            if all(s[k].isdigit() for s in data):meta[k]=sum(int(s[k]) for s in data)
        activity[tag]=meta
    meta=dict(manifest=sha(MANIFEST),previous=sha(PREVIOUS/'proof.csv.gz'),
              files={p.name:sha(p) for p in sorted(dest.iterdir())},activity=activity)
    (dest/'versions.json').write_text(json.dumps(meta,indent=2)+'\n')


def verify(dest,negative=True):
    meta=json.loads((dest/'versions.json').read_text())
    assert sha(MANIFEST)==meta['manifest'] and sha(PREVIOUS/'proof.csv.gz')==meta['previous']
    for name,digest in meta['files'].items():assert sha(dest/name)==digest
    initial=originals()
    manifest=indexed(MANIFEST)
    records=ledger(dest,initial,manifest)
    def compare(label,data):
        assert rows(dest/(label+'.csv'))==[{k:str(v) for k,v in r.items()} for r in data]
    compare('ledger',records)
    compare('groups',groups(records))
    with gzip.open(dest/'additions.csv.gz','rt',newline='') as f:
        extra=list(csv.DictReader(f))
    changed={int(r['case']):r for r in extra}
    assert len(changed)==len(extra)
    assert set(changed)=={r['case'] for r in records if r['lo']>int(initial[r['case']]['lo'])}
    reverse=indexed(dest/'reverse.csv')
    parts=indexed(dest/'parts.csv')
    assert {r['case'] for r in records if r['result']=='dead'}==set(reverse)|{i for i,r in parts.items() if r['cut']=='0'}
    summary=Counter()
    cards=0
    for r in records:
        i=r['case']
        raw=BASE/'pilot'/f'{i}.txt'
        assert sha(raw)==manifest[i]['sha256']
        deck=[tuple(map(int,s.split())) for s in raw.read_text().splitlines()]
        assert len(deck)==r['n']==int(manifest[i]['n'])
        a=initial[i]
        played=list(map(int,a['prefix'].split()))
        assert len(played)==int(a['steps'])
        assert bool(int(a['win']))==(r['result']=='won')
        summary[r['result']]+=1
        if r['lo']>=0:
            b=changed.get(i,a)
            assert int(b['lo'])==r['lo']
            path=played[:r['lo']]+list(map(int,b['suffix'].split()))
            assert len(path)==len(deck)
            check_path(deck,path,True)
            cards+=len(path)
        if not negative:continue
        if i in reverse:
            trace=cut(deck)
            q=reverse[i]
            assert q['sha256']==manifest[i]['sha256']
            assert (len(trace),sum(trace),max(trace))==tuple(int(q[k]) for k in ('empty_after','states','width'))
        if i in parts:
            q=parts[i]
            assert q['sha256']==manifest[i]['sha256'] and int(q['cut'])>=r['hi']
            remove=set(played[:int(q['cut'])])
            rest=[t for j,t in enumerate(deck) if j not in remove]
            project=tuple(map(int,q['projection'].split()))
            assert project in components(rest)
            part=[t for t in rest if t[3] in project]
            assert len(part)==int(q['n'])
            assert exhaust(part,1500000)=={k:int(q[k]) for k in ('steps','states','width')}
    print(summary,summary.total()-summary['dead'],'legal paths',cards,'actions',len(extra),'improved witnesses',
          len(reverse)+len(parts) if negative else 0,'negative checks',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--archive',type=Path)
    p.add_argument('--paths-only',action='store_true')
    args=p.parse_args()
    if args.archive:archive(args.archive)
    verify(ARCHIVE,not args.paths_only)
