"""Predefined conditional test from ORDER.md. Never persist a face, location or trajectory."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from itertools import permutations
import json
from math import lcm
from random import Random
import subprocess
import sys
from evidence import digest, HERE, WORK, before_change, read_recent, save
from prequential import frame

SEED = 923462817
LENGTHS = tuple(range(64,321,32))
DRAWS = 1000000
EXE = WORK/'seq1.exe'


def sequence(events):
    known = {}
    order = []
    initial = 0
    for i,e in enumerate(before_change(events)):
        past,visible = frame(e['situation'])
        assert all(known[q]==k for q,k in past.items())
        for p,(tile,lit) in visible.items():
            if p in known:assert known[p]==tile.k
        for p in sorted(visible.keys()-known.keys(),key=lambda p:(p[1],p[0],p[2])):
            tile,lit = visible[p]
            known[p] = tile.k
            order.append(tile.k)
        if i==0:initial = len(order)
    return order,initial


def stat(word,edge):
    n = len(word)
    full = Counter(word)
    den = lcm(*full.values())
    assert den<2**54 and n>=2*edge
    best = None
    for m in range(edge,n-edge+1):
        left = Counter(word[:m])
        unit = sum(left[k]**2*(den//count) for k,count in full.items())
        v = sum(Fraction((n*left[k]-m*count)**2,count*m*(n-m)) for k,count in full.items())
        assert v==Fraction(n*(n*unit-m*m*den),den*m*(n-m))
        if best is None or v>best[0]:best=v,m,unit
    return best


def query(word,edge,seed,reps):
    v,m,unit = stat(word,edge)
    sizes = sorted(Counter(word).values())
    return ' '.join(str(k) for k in [seed,reps,len(sizes),edge,m,unit,*sizes]),v,m


def call(lines):
    result = subprocess.check_output([EXE],input='\n'.join(lines)+'\n',text=True)
    assert len(result.splitlines())==len(lines)
    return [tuple(map(int,row.split())) for row in result.splitlines()]


def audit():
    rng = Random(SEED)
    tests = []
    checks = []
    count = 0
    for deck in ['000111','001122','00011122','01111222','011223','000000']:
        for edge in (1,2):
            truth = [stat(v,edge)[0] for v in set(permutations(deck))]
            count+=len(truth)
            for i in range(8):
                p = rng.sample(deck,len(deck))
                cmd,v,m = query(p,edge,0,0)
                tests.append(cmd)
                checks.append((sum(t>=v for t in truth),len(truth)))
    assert call(tests)==checks
    return dict(thresholds=len(tests),permutations=count)


def main():
    assert sys.platform=='win32' and __debug__
    build = json.loads(EXE.with_suffix('.json').read_bytes())
    assert digest(EXE)==build['exe'] and digest(HERE/build['source'])==build['sha256']
    out = dict(build=build,source={p.name:digest(p) for p in (
               HERE/'ORDER.md',HERE/'order_test.py',HERE/'evidence.py',HERE/'prequential.py')},
               thresholds=LENGTHS,edge=16,seed=SEED,trials=DRAWS,adjustment=4*len(LENGTHS),
               slots=16,checks=audit(),games={})
    commands = []
    revealed = 0
    for i,events in read_recent().items():
        word,start = sequence(events)
        revealed+=len(word)-start
        out['games'][i]=dict(read=len(word),initial=start,tests={})
        for n in LENGTHS:
            if len(word)<n:continue
            key = SEED+100000*i+20*n
            for j in range(16):
                line,v,m = query(word[:n],16,key+j,DRAWS//16)
                commands.append(((i,n),line))
            out['games'][i]['tests'][n]=dict(max_pearson=float(v),cut=m,at_least=0,draws=0)
    assert revealed==345
    with ThreadPoolExecutor(16) as pool:
        for ((i,n),line),response in zip(commands,pool.map(call,([v] for k,v in commands))):
            ge,count = response[0]
            t = out['games'][i]['tests'][n]
            t['at_least']+=ge
            t['draws']+=count
    for i,o in out['games'].items():
        for n,t in o['tests'].items():
            assert t['draws']==DRAWS
            t['p'] = (t['at_least']+1)/(DRAWS+1)
            t['adjusted'] = min(1.,t['p']*out['adjustment'])
            print(i,n,t['cut'],round(t['max_pearson'],3),t['at_least'],round(t['adjusted'],7))
    save('order_test',out)


if __name__=='__main__':
    main()
