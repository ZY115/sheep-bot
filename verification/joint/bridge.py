"""A reserve tile is an isolated public action for the frozen card proposal."""
from dataclasses import replace

import solver


def rank(s,**kwargs):
    if (s.mixed or s.held>=0 or not any(s.out) or s.kinds<12
            or any(t.x>=1000 or t.y>=80 for t in s.tiles)):
        return solver.decide(s,**kwargs)
    if len(s.bar)==6 and not (any(t.lit and s.bar.count(t.kind)==2 for t in s.tiles)
                              or any(n and s.bar.count(k)==2 for k,n in enumerate(s.out))):
        return solver.decide(s,**kwargs)
    cards=list(s.tiles)
    index=list(range(len(cards)))
    col=0
    for k,n in enumerate(s.out):
        for _ in range(n):
            cards.append(solver.Tile(4+col*12,88,1000,k,-1))
            index.append(-1-k)
            col+=1
    proxy=replace(s,tiles=cards,out=[0]*s.kinds,mind=[])
    a=solver.decide(proxy,**kwargs)
    if not a.options or not a.line or any(i<0 or i>=len(index) for i in a.line):
        return solver.decide(s,**kwargs)
    seen=set()
    options=[]
    for x in a.options:
        if 0<=x.tile<len(index) and index[x.tile] not in seen:
            options.append(replace(x,tile=index[x.tile],route_moves=-1))
            seen.add(index[x.tile])
    # Synthetic coordinates are never passed to the physical judge or saved
    # as reconstruction history. Reobserve after the first actual action.
    return replace(a,options=options,line=[index[a.line[0]]],mind=[])
