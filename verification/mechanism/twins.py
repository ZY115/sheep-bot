"""Counterfactual synthetic deals. Same geometry and color totals, seven assignment rules.

The judge owns keys, certificates and deck labels. The player gets public observations only.
No real games, positions, images, number sequences or target outcomes are inputs.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import subprocess
import sys
from time import perf_counter
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = ROOT/'out/mechanism'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()

sys.path.insert(0,str(ROOT/'verification'/'foresight'))
from foundation import LEVELS, GENERATOR, JOBS, paired

SUITES = {'sample':(1870000000,320),'validate':(1871000000,640),'confirm':(1872000000,1280)}
FAMILIES = ('urn','high','depth','height','path','remix','triples')


def path_order(b,rng):
    open_set = sorted(b.active)
    count = list(map(len,b.above))
    order = []
    while open_set:
        i = open_set.pop(rng.randrange(len(open_set)))
        order.append(i)
        for j in b.below[i]:
            count[j]-=1
            if not count[j]:open_set.append(j)
    assert len(order)==b.n
    return order


def place_bag(order,seq):
    ans = [-1]*len(order)
    assert len(order)==len(seq)
    for i,c in zip(order,seq):
        assert ans[i]<0
        ans[i] = c
    assert min(ans)>=0
    return ans


def path_colors(totals,rng):
    """Random legal path with exactly these type counts, without peeking during subsequent play."""
    remaining = [t for t,c in sorted(totals.items()) for _ in range(c)]
    slots = Counter()
    placed = []
    while remaining:
        n = sum(slots.values())
        pairs = 2 in slots.values()
        if n<5 or (n==5 and pairs):
            j = rng.randrange(len(remaining))
        else:
            # Never leave six singles. Every nonzero remainder has a future partner.
            j = rng.choice([i for i,t in enumerate(remaining) if slots[t]>=(1 if n==5 else 2)])
        t = remaining.pop(j)
        slots[t] = (slots[t]+1)%3
        placed.append(t)
    assert not sum(slots.values())
    return placed


def heights(b):
    order = sorted(range(b.n),key=lambda i:-b.cards[i][2])
    depth = [0]*b.n
    height = [0]*b.n
    for i in order:depth[i] = 1+max((depth[j] for j,m in b.above[i]),default=0)
    for i in reversed(order):height[i] = 1+max((height[j] for j in b.below[i]),default=0)
    return depth,[-x for x in height]


def shuffle_blocks(seq,key,rng):
    groups = defaultdict(list)
    for i,k in enumerate(key):groups[k].append(i)
    copy = list(seq)
    for k,idx in sorted(groups.items()):
        vals = [copy[i] for i in idx]
        rng.shuffle(vals)
        for i,v in zip(idx,vals):copy[i]=v
    return copy


def high_groups(totals,key,rng):
    symbols = sorted(totals)
    rng.shuffle(symbols)
    active = set(symbols[:rng.randint(5,7)])
    up,base = [],[]
    for c,t in sorted(totals.items()):
        (up if c in active else base).extend([c]*(t//3))
    rng.shuffle(up)
    layers = defaultdict(list)
    for i,t in enumerate(key):layers[t].append(i)
    result = [-1]*len(key)
    left = []
    for _,idx in sorted(layers.items()):
        rng.shuffle(idx)
        while up and len(idx)>=3:
            c = up.pop()
            for t in range(3):result[idx.pop()]=c
        left.extend(idx)
    base.extend(up)
    rng.shuffle(base)
    tail = [c for _,c in sorted((i*3+j+rng.gauss(0,10),c)
                                  for i,c in enumerate(base) for j in range(3))]
    for i,t in zip(left,tail):result[i]=t
    return result


def witness(b,colors,order):
    assert len(order)==b.n
    left = (1<<b.n)-1
    bar = []
    peak = 0
    for i in order:
        assert left>>i&1 and not b.edges[i]&left
        left ^= 1<<i
        t = colors[i]
        if bar.count(t)==2:bar = [c for c in bar if c!=t]
        else:bar.append(t)
        assert len(bar)<=6
        peak = max(peak,len(bar))
    assert not left and not bar
    return peak


def deals(coords,colors,seed):
    b = paired.Board([(*p,t) for p,t in zip(coords,colors)],0)
    hist = Counter(colors)
    assert len(hist)==15 and max(hist.values())-min(hist.values())<=3
    assert all(t%3==0 for t in hist.values())
    rng = Random(seed+110313)
    d,h = heights(b)
    recipe = {'urn':colors,'high':high_groups(hist,h,rng)}
    blocks = [k for k,v in sorted(hist.items()) for _ in range(v//3)]
    rng.shuffle(blocks)
    arranged = [t for t in blocks for _ in range(3)]
    sigma = rng.uniform(4,26)
    packet = [c for _,c in sorted((i+rng.gauss(0,sigma),c) for i,c in enumerate(arranged))]
    ties = [rng.random() for _ in colors]
    for name,key in [('depth',d),('height',h)]:
        ids = sorted(range(b.n),key=lambda i:(key[i],ties[i]))
        recipe[name] = place_bag(ids,packet)
    path = path_order(b,rng)
    recipe['path'] = place_bag(path,path_colors(hist,rng))
    recipe['remix'] = shuffle_blocks(recipe['path'],d,rng)
    recipe['triples'] = place_bag(path,arranged)
    assert all(Counter(seq)==hist for seq in recipe.values())
    assert Counter(zip(recipe['path'],d))==Counter(zip(recipe['remix'],d))
    assert tuple(recipe)==FAMILIES
    peaks = {name:witness(b,recipe[name],path) for name in ['path','triples']}
    assert peaks['triples']==2
    return recipe,path,peaks


def generate(task):
    dataset,early,count = task
    start,_ = SUITES[dataset]
    folder = WORK/dataset
    expr = ''.join(f'{start+i} 15 random\n' for i in range(early,early+count))
    lines = subprocess.check_output([LEVELS],input=expr,text=True).splitlines()
    assert len(lines)==count
    result = []
    for j,line in enumerate(lines):
        case = early+j
        seed,n,*raw = map(int,line.split())
        assert seed==start+case and len(raw)==5*n
        unsorted = [(tuple(raw[i:i+3]),raw[i+3]) for i in range(0,len(raw),5)]
        unsorted.sort()
        Random(seed+661113).shuffle(unsorted)
        points = [p for p,t in unsorted]
        assert len(set(points))==n
        recipe,order,peaks = deals(points,[t for p,t in unsorted],seed)
        signature = sha256(str(sorted(points)).encode()).hexdigest()
        witness_file = folder/'witnesses'/f'{case}.txt'
        cert = ' '.join(map(str,order)).encode()
        witness_file.write_bytes(cert)
        for k,(name,colors) in enumerate(recipe.items()):
            index = case*len(FAMILIES)+k
            content = ''.join('%d %d %d %d\n'%(*p,t) for p,t in zip(points,colors)).encode()
            (folder/f'{index}.txt').write_bytes(content)
            result.append(dict(case=index,shape=case,group=name,seed=seed,n=n,geometry=signature,
                               sha256=sha256(content).hexdigest(),peak=peaks.get(name,''),
                               witness=sha256(cert).hexdigest() if name in peaks else ''))
    return result


def make(dataset):
    assert sys.platform=='win32' and __debug__ and digest(LEVELS)==GENERATOR and JOBS==16
    folder = WORK/dataset
    folder.mkdir(parents=True)
    (folder/'witnesses').mkdir()
    start,n = SUITES[dataset]
    now = perf_counter()
    all_rows = []
    assert not n%8
    with ProcessPoolExecutor(JOBS) as pool:
        for block in pool.map(generate,[(dataset,i,8) for i in range(0,n,8)]):
            all_rows.extend(block)
    assert len(all_rows)==n*len(FAMILIES) and len({v['sha256'] for v in all_rows})==len(all_rows)
    assert len({v['geometry'] for v in all_rows})==n
    with (folder/'manifest.csv').open('x',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(all_rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(all_rows)
    info = dict(version=sys.version.split()[0],seed=start,shapes=n,decks=n*len(FAMILIES),
                generator=GENERATOR,families=FAMILIES,source=digest(Path(__file__)),
                jobs=JOBS,judge=digest(ROOT/'verification/items/table.py'),
                manifest=digest(folder/'manifest.csv'),
                head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip())
    (folder/'build.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf8',newline='\n')
    print(dataset,info['decks'],info['manifest'],round(perf_counter()-now,2),flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('sets',nargs='+',choices=SUITES)
    for name in p.parse_args().sets:make(name)
