"""Paired synthetic mechanism trials on Windows. See twins.py. No observational archive."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
import json
import shlex
import subprocess
import sys
from time import perf_counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from twins import ROOT,HERE,WORK,SUITES,JOBS,FAMILIES,GENERATOR,paired,digest
from foundation import plan48, FLAGS
import match

LOCKS = {
    'sample':'76586183a486b073cf950951da7a22f4580321f07e52e86e569b88a25e0365c1',
    'validate':'f70969402ac928fa24f1134961771b42f00820a9d93a5832782d3990eb8801f2',
    'confirm':'9d1a84177a7c22da6c30fac5873fcc8f81157486fbd984944773ba51b9129777'}


def data(name):
    start,n = SUITES[name]
    folder = WORK/name
    path = folder/'manifest.csv'
    assert digest(path)==LOCKS[name]
    build = json.loads((folder/'build.json').read_bytes())
    assert build['generator']==GENERATOR and build['source']==digest(HERE/'twins.py')
    rows = list(csv.DictReader(path.read_text().splitlines()))
    assert len(rows)==n*len(FAMILIES)
    signatures = {}
    for i,row in enumerate(rows):
        j,k = divmod(i,len(FAMILIES))
        assert int(row['case'])==i and int(row['shape'])==j and row['group']==FAMILIES[k]
        assert int(row['seed'])==start+j and signatures.setdefault(j,row['geometry'])==row['geometry']
    assert len(set(signatures.values()))==n
    return rows


def cards(row,name):
    body = (WORK/name/(row['case']+'.txt')).read_bytes()
    assert sha256(body).hexdigest()==row['sha256']
    parsed = [tuple(map(int,line.split())) for line in body.splitlines()]
    assert len(parsed)==int(row['n'])
    return parsed


def board(row,dataset):
    # Common shuffle salt depends only on shape. It never enters the observation packet.
    return paired.Board(cards(row,dataset),77058943+int(row['geometry'][:14],16))


def check_block(task):
    # Independent verification. The player process never reads the witness file.
    name,rows = task
    first = None
    hist = None
    totals = {}
    reps = {}
    for row in rows:
        deck = cards(row,name)
        pos = [c[:3] for c in deck]
        labels = [c[3] for c in deck]
        if first is None:
            first = pos
            assert len(set(pos))==len(pos)
            assert sha256(str(sorted(first)).encode()).hexdigest()==row['geometry']
            hist = Counter(labels)
            assert len(hist)==15 and max(hist.values())-min(hist.values())<=3
            assert all(c%3==0 for c in hist.values())
            rank = {}
            for i in sorted(range(len(pos)),key=lambda k:-pos[k][2]):
                x,y,z = pos[i]
                rank[i] = 1+max((r for j,r in rank.items() if abs(pos[j][0]-x)<8 and
                                 abs(pos[j][1]-y)<8 and pos[j][2]>z),default=0)
        assert first==pos and Counter(labels)==hist
        if row['group'] in ('path','remix'):
            reps[row['group']] = Counter((rank[i],t) for i,t in enumerate(labels))
        if row['witness']:
            cert = WORK/name/'witnesses'/(row['shape']+'.txt')
            assert digest(cert)==row['witness']
            order = list(map(int,cert.read_bytes().split()))
            assert sorted(order)==list(range(len(deck)))
            live = set(order)
            c = Counter()
            peak = 0
            for i in order:
                x,y,z = pos[i]
                assert not any(pos[j][2]>z and abs(pos[j][0]-x)<8 and abs(pos[j][1]-y)<8 for j in live)
                live.remove(i)
                c[labels[i]]+=1
                peak = max(peak,sum(t%3 for t in c.values()))
            assert not live and peak==int(row['peak'])<=6
            totals[row['group']] = peak
    assert reps['path']==reps['remix'] and totals['triples']==2
    return totals['path']


def audit():
    signatures,hashes = set(),set()
    out = {}
    for name in SUITES:
        rows = data(name)
        for r in rows:
            assert r['sha256'] not in hashes
            hashes.add(r['sha256'])
        shapes = set(r['geometry'] for r in rows)
        assert signatures.isdisjoint(shapes)
        signatures.update(shapes)
        k = len(FAMILIES)
        with ProcessPoolExecutor(JOBS) as pool:
            peaks = Counter(pool.map(check_block,[(name,rows[i:i+k]) for i in range(0,len(rows),k)],chunksize=5))
        out[name] = dict(manifest=LOCKS[name],decks=len(rows),path_peaks=peaks,triples=len(shapes))
        print(name,out[name],flush=True)
    (WORK/'checked.json').write_text(json.dumps(out,indent=2)+'\n',newline='\n')


def initialize(cfg):
    match.initialize(cfg)
    match.board = board


def fingerprints(cfg):
    return match.fingerprints(cfg)|{str(p.relative_to(ROOT).as_posix()):digest(p) for p in
                                    [Path(__file__),HERE/'twins.py']}


def run(cfg):
    assert sys.platform=='win32' and __debug__ and cfg.name.isalnum() and cfg.count is None
    assert paired.SIMS==240 and JOBS==16 and digest(paired.EXE)==paired.MODEL
    assert cfg.dataset in ('sample','validate'), 'require locked confirm script'
    plan48.sources()
    folder = WORK/'trials'/cfg.name
    rows = data(cfg.dataset)
    assert json.loads((WORK/'checked.json').read_bytes())[cfg.dataset]['manifest']==LOCKS[cfg.dataset]
    folder.mkdir(parents=True)
    meta = dict(head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                args=vars(cfg),manifest=LOCKS[cfg.dataset],files=fingerprints(cfg),
                backend=paired.MODEL,policy=plan48.LOCK,rollouts=paired.SIMS,threads=1,jobs=JOBS,
                millis=0,compiler='Zig 0.15.2',flags=FLAGS,python=sys.version.split()[0])
    (folder/'meta.json').write_text(json.dumps(meta,sort_keys=True,indent=2)+'\n',newline='\n')
    start = perf_counter()
    outcomes = Counter()
    with ProcessPoolExecutor(JOBS,initializer=initialize,initargs=(cfg,)) as pool, (folder/'games.csv').open('x',newline='') as f:
        for n,r in enumerate(pool.map(match.episode,rows),1):
            if n==1:
                writer = csv.DictWriter(f,fieldnames=list(r),lineterminator='\n')
                writer.writeheader()
            assert int(r['case'])==n-1
            writer.writerow(r)
            outcomes[r['group']]+=r['win']
            if n%560==0:
                f.flush()
                print(cfg.name,n,[outcomes[k] for k in FAMILIES],round(perf_counter()-start,2),flush=True)
    assert n==len(rows) and fingerprints(cfg)==meta['files']
    print(cfg.name,digest(folder/'games.csv'))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('dataset',choices=['audit','sample','validate'])
    p.add_argument('configs',nargs='*')
    a = p.parse_args()
    if a.dataset=='audit':
        audit()
    else:
        for x in a.configs:
            cfg = match.parse(shlex.split(x))
            cfg.dataset = a.dataset
            run(cfg)
