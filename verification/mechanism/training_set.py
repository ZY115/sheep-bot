"""Separate assignment-shift training pool. No recorded game, policy or evaluation outcomes."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import json
from random import Random
import struct
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from twins import ROOT,HERE,WORK,SUITES,FAMILIES,LEVELS,GENERATOR,JOBS,digest,deals,paired

DEST = WORK/'adapt'
TYPES = (*FAMILIES,'drift')
FIRST = 1880000000
PER = 1600
SHARDS = 40


def record(i,line):
    seed,n,*raw = map(int,line.split())
    assert seed==FIRST+i and len(raw)==5*n
    rng = Random(seed+9231323)
    items = [(tuple(raw[j:j+3]),raw[j+3]) for j in range(0,len(raw),5)]
    items.sort()
    rng.shuffle(items)
    geom = [p for p,c in items]
    assert len(set(geom))==n
    old = [c for p,c in items]
    b = paired.Board([(*p,c) for p,c in items],0)
    family = rng.choice(TYPES)
    if family=='drift':
        # A continuous change across two overlapping symbol pools, retaining exact totals.
        bias = rng.sample(range(15),15)
        noisy = [bias[k]+rng.gauss(0,3.0) for k in old]
        ids = sorted(range(n),key=lambda j:-geom[j][2]+rng.uniform(-3,3))
        colors = [-1]*n
        for j,(_,c) in zip(ids,sorted(zip(noisy,old))):colors[j] = c
    elif family=='urn':colors=old
    else:
        recipe,_,_ = deals(geom,old,seed)
        colors = recipe[family]
    assert Counter(colors)==Counter(old)
    words = [i,n,0,0]
    for j,((x,y,z),k) in enumerate(zip(geom,colors)):
        p = b.thickness[j]
        assert 0<=x<80 and 0<=y<88 and 0<=z<256 and 0<=p<=14 and 0<=k<15
        words.append(x|(y<<7)|(z<<14)|((p+1)<<22)|(k<<26))
    words.extend([0]*(444-len(words)))
    return struct.pack('<444i',*words),family,sha256(str(sorted(geom)).encode()).hexdigest()


def chunk(task):
    k,start,n = task
    first = PER*k+start
    expr = ''.join(f'{FIRST+i} 15 random\n' for i in range(first,first+n))
    lines = subprocess.check_output([LEVELS],input=expr,text=True).splitlines()
    assert len(lines)==n
    result = [record(i,line) for i,line in enumerate(lines,first)]
    return k,start,b''.join(v for v,_,_ in result),[(name,g) for _,name,g in result]


def path(k):
    return DEST/f'zone{k:02d}.bin'


def check(k):
    z = path(k)
    meta = json.loads(z.with_suffix('.json').read_bytes())
    assert meta['id']==k and meta['generator']==GENERATOR and meta['source']==digest(Path(__file__))
    assert meta['twins']==digest(HERE/'twins.py') and meta['table']==digest(ROOT/'verification/items/table.py')
    assert z.stat().st_size==PER*1776 and meta['sha256']==digest(z)
    assert len(meta['rows'])==PER and all(name in TYPES for name,g in meta['rows'])
    return meta


def build(a):
    assert __debug__ and sys.platform=='win32' and digest(LEVELS)==GENERATOR and 0<a.count<=SHARDS
    DEST.mkdir(parents=True,exist_ok=True)
    seen = set()
    for name in SUITES:
        import csv
        for r in csv.DictReader((WORK/name/'manifest.csv').read_text().splitlines()):
            seen.add(r['geometry'])
    pending = [k for k in range(a.count) if not path(k).with_suffix('.json').exists()]
    jobs = [(k,b,20) for k in pending for b in range(0,PER,20)]
    commit = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    counts = Counter()
    with ProcessPoolExecutor(JOBS) as pool:
        for k,start,block,rows in pool.map(chunk,jobs):
            if start==0:
                buf = bytearray()
                batch = []
            assert len(batch)==start
            buf.extend(block)
            batch.extend(rows)
            if len(batch)==PER:
                dest = path(k)
                assert not dest.exists()
                dest.write_bytes(buf)
                meta = dict(id=k,sha256=digest(dest),source=digest(Path(__file__)),head=commit,
                            first=FIRST+PER*k,generator=GENERATOR,rows=batch,twins=digest(HERE/'twins.py'),
                            table=digest(ROOT/'verification/items/table.py'))
                dest.with_suffix('.json').write_text(json.dumps(meta,sort_keys=True)+'\n',newline='\n')
                print('training shard',k,len(batch),flush=True)
    hashes = []
    for k in range(a.count):
        info = check(k)
        hashes.append(digest(path(k).with_suffix('.json')))
        for j,(name,g) in enumerate(info['rows']):
            assert g not in seen
            seen.add(g)
            counts[('validation' if j%20==19 else 'training')+'_'+name]+=1
    result = dict(initial=FIRST,shards=a.count,per=PER,counts=counts,hashes=hashes,jobs=JOBS)
    dst = DEST/f'index{a.count}.json'
    body = json.dumps(result,sort_keys=True,indent=2)+'\n'
    if dst.exists():assert dst.read_text()==body
    else:dst.write_text(body,newline='\n')
    print('verified',sum(counts.values()),digest(dst),counts,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--count',type=int,default=SHARDS)
    build(p.parse_args())
