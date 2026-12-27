"""Independent CPU check of all sampled particles in one training batch.

Replay geometric legality and bar contents from the synthetic simulator's
input and the final physical actions only after the sampling graph stops.
No actor or board generator is called from this module.
"""
from collections import Counter
from math import isclose
from statistics import fmean
import numpy as np


def check(decks,choices,valid,counts,active,passed,parents,advantages,values,span,progress,split):
    stages,groups,k=active.shape
    ix=np.arange(k)
    used=reborn=terminated=wins=0
    for g,deck in enumerate(decks.tolist()):
        n=deck[0]
        cards=[deck[2+19*j:2+19*(j+1)] for j in range(n)]
        assert n%3==0 and all(c%3==0 for c in Counter(c[0]for c in cards).values())
        kind=[t[0]for t in cards]
        above=[set(t[5:5+t[3]])for t in cards]
        under=[[]for _ in cards]
        for i,cover in enumerate(above):
            for j in cover:under[j].append(i)
        top={i for i,c in enumerate(above)if not c}
        states=[(set(),top.copy(),[])for _ in ix]
        from_parent=[]
        before=[]
        path=[]
        mult=1.
        for j in range(stages):
            survive=[False]*k
            old=[]
            assert all(bool(active[j,g,a])==(z is not None) for a,z in enumerate(states))
            for a,z in enumerate(states):
                col=g*k+a
                old.append(z is not None)
                for step in range(j*span,(j+1)*span):
                    assert bool(valid[step,col])==(z is not None)
                    if z is None:continue
                    gone,bright,tray=z
                    assert len(gone)==step
                    legal=bright if len(tray)<6 else {i for i in bright if tray.count(kind[i])==2}
                    assert len(legal)==counts[step,col]
                    i=int(choices[step,col])
                    assert i in legal and i not in gone and above[i]<=gone
                    gone.add(i)
                    bright.remove(i)
                    for u in under[i]:
                        if above[u]<=gone:bright.add(u)
                    t=kind[i]
                    if tray.count(t)==2:tray[:]=[p for p in tray if p!=t]
                    else:tray.append(t)
                    assert len(tray)<7
                    used+=1
                    if len(gone)==n:
                        assert not tray
                        survive[a]=True
                        wins+=1
                        z=None
                    elif len(tray)==6 and all(tray.count(kind[i])<2 for i in bright):
                        terminated+=1
                        z=None
                states[a]=z
                if z is not None:survive[a]=True
            assert survive==passed[j,g].tolist()
            before.append(mult if split else 1.)
            mult*=sum(survive)/k
            p=parents[j,g].tolist()
            for a,v in enumerate(p):
                if survive[a] or not split or not any(survive):assert v==a
                elif j*span+span<n:
                    assert survive[v]
                    reborn+=1
            path.append((old,survive))
            from_parent.append(p)
            states=[None if states[v]is None else tuple(q.copy() for q in states[v])for v in p]
        assert all(z is None for z in states)
        # Recompute the per-parent conditional credit with Python lists.
        tail=[0.]*k
        stop=(n+span-1)//span
        for j in reversed(range(stages)):
            old,survive=path[j]
            credit=1. if j==stop-1 else progress/max(1,stop-1)
            future=tail
            tail=[]
            for a,alive in enumerate(survive):
                kids=[future[b]for b in ix if from_parent[j][b]==a]
                tail.append(credit+fmean(kids)if alive else 0.)
            for a in ix:
                centered=tail[a]-fmean(tail[b]for b in ix if b!=a)
                expected=before[j]*centered if old[a]else 0.
                assert isclose(advantages[j,g,a],expected,abs_tol=2.e-6)
                assert isclose(values[j,g,a],tail[a],abs_tol=2.e-6)
    return dict(deals=groups,replicas=k,applied=used,replacements=reborn,
                expired=terminated,completed_particles=wins)
