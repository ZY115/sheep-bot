"""Make a two-layer reserve legible to the public card policy.

The proxy has no reserve and uses two distant bands outside the main board.
A covered reserve card stays dim at its own column, underneath its actual top.
No inferred order for the singletons is needed. Always return one real tap.
"""
from dataclasses import replace
import solver


def project(s):
    cards=[]
    index=[]
    for i,t in enumerate(s.tiles):
        if t.x>=1000:
            if t.x not in (1000,1016,1032):return None
            t=replace(t,x=4+t.x-1000,y=104,pile=-1)
        elif t.y>=80:return None
        cards.append(t)
        index.append(i)
    col=0
    for k,n in enumerate(s.out):
        for _ in range(n):
            cards.append(solver.Tile(4+col*12,88,1000,k,-1))
            index.append(-1-k)
            col+=1
    if col>3 or len(cards)>58:return None
    # An undo forbids an immediate retap, not a later one. Do not remove a
    # blocker to simulate this prohibition. Filter the proposed action instead.
    v=replace(s,tiles=cards,out=[0]*s.kinds,mind=[],mixed=False,held=-1)
    return v,index


def rank(s,**args):
    packet=project(s)
    if packet is None:return None
    v,index=packet
    a=solver.decide(v,**args)
    seen=set()
    options=[]
    for x in a.options:
        if not 0<=x.tile<len(index):continue
        k=index[x.tile]
        if k in seen or (k>=0 and (k==s.held or not s.tiles[k].lit)):continue
        if len(s.bar)>=6 and s.bar.count(s.tiles[k].kind if k>=0 else -1-k)!=2:continue
        seen.add(k)
        options.append(replace(x,tile=k,route_moves=-1))
    if not options:return None
    return replace(a,options=options,line=[options[0].tile],mind=[])
