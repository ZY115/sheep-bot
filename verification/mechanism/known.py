"""Optimize a hindsight prefix using confirmed locations only. No route is exported."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from functools import lru_cache
from random import Random
import json
import subprocess
import sys
from evidence import HERE,WORK,digest,read_recent,before_change,partial,read_state,save

EXE = WORK/'known3.exe'


def blocks(p,q):
    return p[2]<q[2] and max(abs(p[0]-q[0]),abs(p[1]-q[1]))<8


def closure(games,graphs):
    # All blockers of any previously bright card must already have been removed.
    for i,g in graphs.items():
        supports = {p:{q for q in g if blocks(q,p)} for p in g}
        for e in before_change(games[i]):
            old,lit = read_state(e['situation'])
            drawn = set()
            for p in old:
                assert supports[p]<=drawn
                drawn.add(p)
            assert all(supports[p]<=drawn for p in lit)


def replay(rows,order,target):
    remaining = set(range(len(rows)))
    counts = Counter()
    peak = 0
    for j in order:
        assert j in remaining
        remaining.remove(j)
        p,k = rows[j]
        assert all(not blocks(rows[q][0],p) for q in remaining)
        counts[k] = (counts[k]+1)%3
        peak = max(peak,sum(counts.values()))
        assert peak<=6
    used = sum(counts.values())
    assert used<=target and (len(order)-used)%3==0
    return used,(len(order)-used)//3,peak


def brute(rows,target):
    masks = [sum(1<<i for i,(u,c) in enumerate(rows) if blocks(u,p)) for p,k in rows]
    @lru_cache(None)
    def solve(drawn):
        number = Counter(k for i,(p,k) in enumerate(rows) if (drawn>>i)&1)
        slots = sum(j%3 for j in number.values())
        if slots>6:return -1
        best = drawn.bit_count() if slots<=target else -1
        for i,mask in enumerate(masks):
            if not (drawn>>i)&1 and not mask&~drawn:
                best=max(best,solve(drawn|(1<<i)))
        return best
    return solve(0)


def query(rows,target,bits,budget,variant):
    return f'{len(rows)} {target} {bits} {budget} {variant}\n'+''.join(
        f'{x} {y} {h} {k}\n' for (x,y,h),k in rows)


def result(line,rows,target):
    label,*numbers = line.split()
    upper,length,visits,skips,cuts,pruned,*order = map(int,numbers)
    ans = dict(target=target,upper_groups=upper,status=label,search=visits,
               suffix_nodes=skips,feasible_cuts_seen=cuts,ruled_out_lengths=pruned)
    if label=='found':
        assert len(order)==length
        tray,groups,peak = replay(rows,order,target)
        assert groups==upper and (length==len(rows) or tray==target)
        ans.update(length=length,groups=groups,tray=tray,peak=peak,
                   route_digest=sha256(','.join(map(str,order)).encode()).hexdigest())
    else:assert label=='unknown' and not order and not length
    return ans


def check():
    rng = Random(88271)
    data = []
    for t in range(240):
        n = rng.randint(2,12)
        rows = [((rng.choice([0,4,8,12]),rng.choice([0,4,8,12]),i),rng.randrange(1+t%9)) for i in range(n)]
        if t%20==0:rows=[((i*9,0,i),i) for i in range(n)]
        for limit in range(7):data.append((rows,limit))
    commands = ''.join(query(r,k,6,500000,j%4) for j,(r,k) in enumerate(data))
    output = subprocess.check_output([EXE],input=commands,text=True).splitlines()
    assert len(output)==len(data)
    for line,(rows,target) in zip(output,data):
        r = result(line,rows,target)
        assert r['status']=='found' and r['length']==brute(rows,target)
    return len(data)


def task(job):
    i,rows,target,bits,limit,v = job
    line = subprocess.check_output([EXE],input=query(rows,target,bits,limit,v),text=True)
    out = result(line,rows,target)
    print(i,target,out['status'],out['upper_groups'],out.get('length'),out['search'],out['suffix_nodes'],flush=True)
    return out


def main(a):
    assert a.variant>=0 and sys.platform=='win32' and __debug__ and a.name.isalnum() and 8<=a.bits<=24
    build = json.loads(EXE.with_suffix('.json').read_bytes())
    assert build['exe']==digest(EXE) and digest(HERE/build['source'])==build['sha256']
    tests = check()
    games = read_recent()
    graphs,_ = partial(games)
    closure(games,graphs)
    results = dict(build=build,cases=tests,source=digest(HERE/'known.py'),reader=digest(HERE/'evidence.py'),
                   args=vars(a),games={})
    jobs = []
    for i,g in graphs.items():
        rows = sorted(g.items(),key=lambda v:(v[0][2],v[0][1],v[0][0]))
        histogram = Counter(g.values())
        results['games'][i] = dict(confirmed=len(g),upper_groups=sum(c//3 for c in histogram.values()),
                                residue=sum(c%3 for c in histogram.values()),conditions={})
        jobs.extend((i,rows,target,a.bits,a.nodes,a.variant) for target in a.limits)
    results['workers'] = min(len(jobs),16)
    with ThreadPoolExecutor(results['workers']) as pool:
        for j,r in zip(jobs,pool.map(task,jobs)):
            results['games'][j[0]]['conditions'][j[2]]=r
    save(a.name,results)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--bits',type=int,default=20)
    p.add_argument('--nodes',type=int,default=3000000)
    p.add_argument('--variant',type=int,default=0)
    p.add_argument('--limits',nargs='+',type=int,default=[0,3,4,6])
    p.add_argument('--name',default='known')
    main(p.parse_args())
