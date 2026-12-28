"""Constructive certificates and proven exclusions for specific reconstructed decks only."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from hashlib import sha256
import json
from random import Random
import subprocess
from evidence import HERE, WORK, complete, digest, save

EXE = WORK/'slot1.exe'


def verify(a,order):
    pts = sorted(a)
    assert sorted(order)==list(range(len(pts)))
    remaining = set(a)
    tray = Counter()
    peak = 0
    for i in order:
        p = x,y,d = pts[i]
        assert p in remaining
        assert not any(z<d and max(abs(x-u),abs(y-v))<8 for u,v,z in remaining)
        remaining.remove(p)
        k = a[p]
        tray[k] = (tray[k]+1)%3
        peak = max(peak,sum(tray.values()))
    assert not remaining and not sum(tray.values())
    return peak


def encode(a,dirn,cap,limit,bits,variant):
    return f'{len(a)} {dirn} {cap} {limit} {bits} {variant}\n'+''.join(
        f'{x} {y} {d} {a[x,y,d]}\n' for x,y,d in sorted(a))


def solve(a,dirn,cap,limit,bits,variant=0):
    raw = subprocess.check_output([EXE],input=encode(a,dirn,cap,limit,bits,variant),text=True)
    status,*data = raw.split()
    visits,hits,far,peak,*order = map(int,data)
    rec = dict(n=len(a),direction=['forward','reverse'][dirn],cap=cap,limit=limit,
               table_bits=bits,variant=variant,status=status,visits=visits,hits=hits,deepest=far)
    if status=='found':
        assert verify(a,order)==peak<=cap and far==len(a)
        rec.update(peak=peak,witness_sha256=sha256(','.join(map(str,order)).encode()).hexdigest())
    else:
        assert not order and not peak and status in ('impossible','unknown')
        if status=='unknown':assert visits==limit
    return rec


def min_slots(a):
    """Independent minimax on small examples. No direction, action or grouping assumptions."""
    t = list(a)
    n = len(t)
    masks = [sum(1<<j for j,(u,v,s) in enumerate(t) if abs(x-u)<8 and abs(y-v)<8 and s<d)
             for x,y,d in t]
    kinds = Counter()
    for i,p in enumerate(t):kinds[a[p]] |= 1<<i
    @lru_cache(None)
    def value(s):
        if s==(1<<n)-1:return 0
        cur = sum((s&m).bit_count()%3 for m in kinds.values())
        return max(cur,min(value(s|1<<i) for i in range(n) if not s>>i&1 and not masks[i]&~s))
    return value(0)


def tests():
    rng = Random(69303)
    # Two single columns with the same 13 observed tiles and identical global type counts.
    common = [k for k in range(4) for _ in range(3)]
    easy = common+[k for k in range(4,11) for _ in range(3)]
    hard = common+list(range(4,11))*3
    assert Counter(easy)==Counter(hard) and easy[:13]==hard[:13]
    assert min_slots({(0,0,i+1):k for i,k in enumerate(easy)})==2
    assert min_slots({(0,0,i+1):k for i,k in enumerate(hard)})==14
    cases = []
    for z in range(240):
        n = 3*rng.randint(2,5)
        cells = [(rng.randrange(4)*4,rng.randrange(4)*4,k+1) for k in range(n)]
        labels = [i% (n//3) for i in range(n)]
        rng.shuffle(labels)
        cases.append(dict(zip(cells,labels)))
    cases.extend({(0,0,i+1):k for i,k in enumerate(seq)} for seq in (easy,hard))
    rows = []
    for a in cases:
        expected = min_slots(a)
        for cap in range(2,7):
            for d in range(2):
                rows.append((encode(a,d,cap,2000000,10,rng.randrange(15)),cap>=expected,d))
    raw = subprocess.check_output([EXE],input=''.join(line for line,_,_ in rows),text=True)
    assert len(raw.splitlines())==len(rows)
    for line,(_,yes,_) in zip(raw.splitlines(),rows):
        assert line.split()[0]==('found' if yes else 'impossible')
    return len(rows)


def batch(jobs,label,verify_small=True):
    build = json.loads(EXE.with_suffix('.json').read_bytes())
    assert digest(EXE)==build['exe'] and digest(HERE/build['source'])==build['sha256']
    checks = tests() if verify_small else 0
    old = complete()
    assert 1<=len(jobs)<=128
    def go(job):
        i,*args = job
        ans = solve(old[i],*args)
        print(i,ans['direction'],ans['cap'],ans['variant'],ans['status'],ans['visits'],ans['deepest'],flush=True)
        return ans
    workers = min(16,len(jobs))
    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(go,jobs))
    save(label,dict(build=build,tests=checks,workers=workers,results=results))


if __name__=='__main__':
    # Order variants are selected for witness speed. Exhaustion uses the unperturbed order.
    jobs = [(174,1,2,5000000,23,0),(174,0,3,5000000,23,3),
            (234,1,2,5000000,23,0),(234,1,3,5000000,23,0),(234,1,4,5000000,23,0),
            (234,1,5,5000000,23,7)]
    batch(jobs,'minimum')
