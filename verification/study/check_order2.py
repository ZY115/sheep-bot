"""Direct pixel ownership and permutation checks, independent of the DAG test."""
import argparse
from itertools import permutations
from random import Random
from order2 import analyze,reverse
from collections import Counter
import json


def shape(x,y):
    # Direct coordinates rather than the solver's 64-bit local mask.
    return {(x+i,y+j) for i in range(8) for j in range(8)}


def ownership(squares,order):
    seen=set()
    exposed=[None]*len(squares)
    for i in order:
        exposed[i]=squares[i]-seen
        seen.update(squares[i])
    return exposed


def trials(n,seed):
    rng=Random(seed)
    stats=Counter()
    for trial in range(n):
        stats['deals']+=1
        positions=rng.sample([(i,j)for i in range(14)for j in range(14)],rng.randint(3,7))
        squares=[shape(x,y)for x,y in positions]
        view=ownership(squares,range(len(positions)))
        frame=[(x,y,1000-i,i,0,int(a==b)) for i,((x,y),a,b) in enumerate(zip(positions,view,squares))if a]
        squares=[s for s,a in zip(squares,view) if a]
        k=len(frame)
        surface=ownership(squares,range(k))
        pairs={(i,j)for i in range(k)for j in range(i+1,k)if squares[i]&squares[j]}
        dark={(i,j)for i,j in pairs if not frame[i][5] and not frame[j][5]}
        got={(e.upper,e.lower):e for e in analyze(frame)}
        assert set(got)==dark
        if not dark:continue
        stats['edges']+=len(dark)
        can=set()
        for order in permutations(range(k)):
            stats['orders']+=1
            rank=[order.index(i)for i in range(k)]
            change=[(i,j)for i,j in pairs if rank[i]>rank[j]]
            if len(change)!=1 or change[0] not in dark:continue
            if ownership(squares,order)==surface:can.add(change[0])
        for (i,j),e in got.items():
            assert e.ambiguous==((i,j)in can)
            if not e.ambiguous:continue
            stats['reversible']+=1
            new=reverse(frame,i,j)
            for u,v in pairs:
                assert (new[u][2]<new[v][2])==((u,v)==(i,j))
                assert new[u][2]!=new[v][2]
            assert all(r[:2]+r[3:]==s[:2]+s[3:]for r,s in zip(frame,new))
            assert surface==ownership(squares,sorted(range(k),key=lambda u:-new[u][2]))
    print(json.dumps(dict(stats,seed=seed),sort_keys=True))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--trials',type=int,default=12000)
    p.add_argument('--seed',type=int,default=902319724)
    a=p.parse_args()
    trials(a.trials,a.seed)
