"""Independent breadth-first replay of all reverse suffixes under a peak-slot cap."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from evidence import complete, save


def scan(args):
    n,a,cap,limit = args
    pts = sorted(a,key=lambda p:(p[2],p[0],p[1]))
    blockers = [0]*n
    above = [[] for _ in pts]
    group = Counter()
    for j,(u,v,h) in enumerate(pts):
        group[a[pts[j]]] |= 1<<j
        for i,(x,y,d) in enumerate(pts[:j]):
            if d<h and abs(x-u)<8 and abs(y-v)<8:
                blockers[i] |= 1<<j
                above[j].append(i)
    masks = [group[a[p]] for p in pts]
    seeds = sum(1<<i for i,b in enumerate(blockers) if not b)
    states = {0:seeds}
    counts = []
    for step in range(n+1):
        if not states:break
        counts.append(len(states))
        if len(states)>limit or step==n:break
        nxt = {}
        for s,available in states.items():
            # Full deck counts are multiples of three. Count remaining cards directly.
            slots = sum((~s&m).bit_count()%3 for m in group.values())
            assert slots<=cap
            left = available
            while left:
                bit = left&-left
                left ^= bit
                i = bit.bit_length()-1
                if slots+2>cap and (~s&masks[i]).bit_count()%3==0:continue
                ss = s|bit
                if ss in nxt:continue
                aa = available^bit
                for j in above[i]:
                    if not blockers[j]&~ss:aa |= 1<<j
                nxt[ss] = aa
        states = nxt
    status = 'impossible' if not states else ('found' if len(counts)==n+1 else 'unknown')
    print(n,cap,status,len(counts)-1,sum(counts),max(counts),flush=True)
    return dict(n=n,cap=cap,status=status,total=sum(counts),max_suffix=len(counts)-1,counts=counts)


if __name__=='__main__':
    old = complete()
    jobs = [(i,old[i],c,1300000) for i,c in [(174,2),(234,2),(234,3),(234,4)]]
    with ProcessPoolExecutor(len(jobs)) as pool:
        res = list(pool.map(scan,jobs))
    save('suffix',res)
