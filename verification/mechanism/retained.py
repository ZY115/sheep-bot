"""Find the last recorded tap consistent with a specified known-only goal.

Use the accepted location and cross-check the past and tray at each recorded
decision. The solver can use later public observations only for retrospective
upper bounds. Actual labels, coordinates, and paths do not leave this process.
"""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from random import Random
from functools import lru_cache
import json
import subprocess
import sys
from evidence import digest,HERE,WORK,read_recent,read_state,above,partial,save
from known import EXE,replay,blocks,query,result,closure

BITS=21
BUDGET=10000000

def trace(events,g):
    a={}
    loose=0
    off=[]
    for e in events:
        if e['event']=='rescue' and e.get('action')=='applied':break
        if e['event']=='plan':
            if e["step"]==0 and a:break
            plan=e
            if len(a)!=e['step']:raise RuntimeError(('plan',len(a),e['step']))
            hist,lit=read_state(e['situation'])
            assert hist==a, (len(hist),len(a),len(set(hist.items())-set(a.items())))
        if e['event']!='accepted':continue
        j=e['step']-plan['step']-1
        ii=plan['answer']['line'][j]
        assert ii>=0
        t=plan['situation']['tiles'][ii]
        f=e['face']
        r=plan['grid']
        x,y=[round((f[c]-r[c+'0'])/r['unit']) for c in 'xy']
        if (x,y)!=(t['x'],t['y']):off.append(e['step'])
        p=x,y,above(x,y,a)
        k=e['face']['kind']
        assert p in g and g[p]==k and t['kind']==k and t['lit']
        assert e['step']==len(a)+1
        a[p]=k
        loose+=int(e['loose'] or not e['face']['sure'])
        assert Counter(e['bar'])==Counter({k:v%3 for k,v in Counter(a.values()).items()})
    assert not loose
    return list(a),off


def command(rows,hand,minimum,taps,bits=BITS,budget=BUDGET,variant=0):
    return query(rows,hand,bits,budget,-1-variant)+f'{len(taps)} {minimum} '+ ' '.join(map(str,taps))+'\n'


def test():
    # For small cases enumerate all legal continuations after a random feasible prefix,
    # independently of the reverse enumeration used by the executable.
    rng=Random(1235935)
    entries = []
    for _ in range(360):
        n = rng.randint(2,13)
        rows = [((rng.randrange(4)*4,rng.randrange(5)*4,i),rng.randrange(7)) for i in range(n)]
        origin = list(range(rng.randint(0,min(n,6))))
        target = rng.randrange(7)
        @lru_cache(None)
        def brute(used):
            hist = Counter(k for j,(p,k) in enumerate(rows) if used>>j&1)
            hand = sum(v%3 for v in hist.values())
            if hand>6:return -1
            best = (used.bit_count()-hand)//3 if hand<=target else -1
            for i,(p,k) in enumerate(rows):
                if used>>i&1:continue
                if all(used>>j&1 or not blocks(q,p) for j,(q,c) in enumerate(rows)):
                    best=max(best,brute(used|1<<i))
            return best
        optimum = brute((1<<len(origin))-1)
        for needed in {max(0,optimum),max(0,min(optimum+1,n//3))}:
            entries.append((rows,target,needed,origin,optimum))
    data = ''.join(command(*t[:4],bits=8,budget=1000000) for t in entries)
    lines = subprocess.check_output([EXE],input=data,text=True).splitlines()
    assert len(lines)==len(entries)
    for line,(rows,target,need,taps,best) in zip(lines,entries):
        if best<need:
            assert line.startswith('excluded ')
        else:
            r = result(line,rows,target)
            assert r['groups']==best
            assert list(map(int,line.split()[7:7+len(taps)]))==taps
    return len(entries)


def last(item):
    i,rows,order,target,goal = item
    seen = {}
    def possible(prefix):
        line = subprocess.check_output([EXE],input=command(rows,target,goal,order[:prefix]),text=True)
        status,upper,n,visits,skips,cuts,pruned,*path = line.split()
        assert status in ['found','excluded'],(i,prefix,target,status)
        report = dict(status=status,search=int(visits),skips=int(skips))
        if status=='found':
            ans = result(line,rows,target)
            route = list(map(int,path))
            assert route[:prefix]==order[:prefix] and ans['groups']==goal
            report.update(length=ans['length'],tray=ans['tray'],peak=ans['peak'],digest=ans['route_digest'])
            report['common']=next((j for j,(x,y) in enumerate(zip(route,order)) if x!=y),min(len(route),len(order)))
        seen[prefix]=report
        return status=='found'
    lo,hi = -1,len(order)+1
    while hi>lo+1:
        k = (lo+hi)//2
        if possible(k):lo=k
        else:hi=k
    assert lo>=0 and seen[lo]['common']==lo
    assert hi>len(order) or seen[hi]['status']=='excluded'
    print(i,target,goal,lo,hi if hi<=len(order) else None,sum(t['search'] for t in seen.values()),flush=True)
    return dict(keep=lo,goal_groups=goal,first_change=hi if hi<=len(order) else None,
                detail=seen[lo],next_test=seen.get(hi),queries=len(seen))


def main():
    assert sys.platform=='win32' and __debug__
    source = WORK/'knownFull.json'
    base = json.loads(source.read_bytes())
    assert base['build']['exe']==digest(EXE)
    assert base['build']['sha256']==digest(HERE/'known.cpp') and base['source']==digest(HERE/'known.py')
    out = dict(evidence=digest(source),src=digest(HERE/'retained.py'),bits=BITS,budget=BUDGET,
               tests=test(),workers=16,games={})
    games=read_recent()
    graphs,_=partial(games)
    closure(games,graphs)
    jobs = []
    for i,g in graphs.items():
        a,off=trace(games[i],g)
        rows = sorted(g.items(),key=lambda v:(v[0][2],v[0][1],v[0][0]))
        ids = {p:j for j,(p,k) in enumerate(rows)}
        order = [ids[p] for p in a]
        slots,groups,peak = replay(rows,order,6)
        out['games'][i]=dict(prefix=len(a),tray=slots,groups=groups,proposal_location_disagreements=off,
                             tests={})
        for t in [0,2,3,6]:
            maximum=base['games'][str(i)]['conditions'][str(t)]
            assert maximum['status']=='found'
            jobs.append((i,rows,order,t,maximum['groups']))
    with ThreadPoolExecutor(16) as pool:
        for job,r in zip(jobs,pool.map(last,jobs)):
            out['games'][job[0]]['tests'][job[3]]=r
    save('retained',out)


if __name__=='__main__':
    main()
