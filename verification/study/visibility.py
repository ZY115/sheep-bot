"""Find a consistent order of overlapping dim tiles using only a public view.

A lit tile is above every overlapping dim tile. A recognized dim tile
needs both a blocker and some uncovered area. Order costs count reversals
of overlapping pairs, not global distances between unrelated tiles.
"""
from dataclasses import replace
from functools import lru_cache


def overlap(x,y,u,v):
    return abs(x-u)<8 and abs(y-v)<8


def mask(x,y,u,v):
    if not overlap(x,y,u,v):return 0
    row=(1<<min(8,u-x+8))-(1<<max(0,u-x))
    return sum(row<<(8*dy) for dy in range(max(0,v-y),min(8,v-y+8)))


def indices(bits):
    while bits:
        low=bits&-bits
        yield low.bit_length()-1
        bits^=low


def minimum(rows,bright,area,weighted=False):
    """Exact minimum cost within one small component. None means unresolved."""
    n=len(rows)
    if n>16:return None
    full=(1<<n)-1
    blocked=[0]*n
    contacts=[{} for _ in rows]
    penalty=[{} for _ in rows]
    for i,(x,y,z,*_) in enumerate(rows):
        for u,v,*_ in bright:blocked[i]|=mask(x,y,u,v)
        for j,(u,v,h,*_) in enumerate(rows):
            if i==j:continue
            cover=mask(x,y,u,v)
            if cover:
                contacts[i][j]=cover
                if z>h:penalty[i][j]=min(8,z-h) if weighted else 1
    if not any(blocked):return None

    @lru_cache(None)
    def search(used):
        if used==full:return (0,())
        best=None
        for i in indices(full^used):
            occ=blocked[i]
            for j,piece in contacts[i].items():
                if (used>>j)&1:occ|=piece
            required=area if rows[i][3]>=0 else min(area,1)
            if not occ or 64-occ.bit_count()<required:continue
            cost=sum(value for j,value in penalty[i].items() if used&(1<<j))
            if best and cost>=best[0]:continue
            suffix=search(used|(1<<i))
            if suffix is None:continue
            item=(cost+suffix[0],(i,)+suffix[1])
            if best is None or item<best:best=item
            if best[0]==0:break
        return best

    solution=search(0)
    search.cache_clear()
    return solution


def fixed(tiles,area=1,weighted=False,only_missing=False,all_unknown=True):
    """rows are (x,y,z,kind,pile,lit). Do not change their order or identity."""
    if not 0<=area<=63:raise ValueError('bad visible area')
    bright=[t for t in tiles if t[5]]
    result=list(tiles)
    if not bright:return result
    unlit={i for i,t in enumerate(tiles) if not t[5] and (all_unknown or t[3]>=0)}
    top=min(t[2] for t in bright)-1
    while unlit:
        start=min(unlit)
        unlit.remove(start)
        group=[start]
        for i in group:
            x,y=tiles[i][:2]
            touch=[j for j in unlit if overlap(x,y,*tiles[j][:2])]
            unlit.difference_update(touch)
            group.extend(touch)
        if len(group)<2:continue
        group.sort(key=lambda i:(-tiles[i][2],tiles[i][1],tiles[i][0]))
        component=[tiles[i] for i in group]
        conflict=False
        for x,y,z,k,_,_ in component:
            occluded=0
            for u,v,h,*_ in bright+component:
                if h>z:occluded|=mask(x,y,u,v)
            if not occluded or (not only_missing and k>=0 and 64-occluded.bit_count()<area):
                conflict=True
                break
        if not conflict:continue
        plan=minimum(component,bright,area,weighted)
        if not plan:continue
        for layer,local in enumerate(plan[1]):
            i=group[local]
            x,y,_,k,p,b=tiles[i]
            result[i]=(x,y,top-layer,k,p,b)
    return result


def repair(s,**opts):
    rows=[(t.x,t.y,t.z,t.kind,t.pile,int(t.lit)) for t in s.tiles]
    corrected=fixed(rows,**opts)
    if corrected==rows:return s
    return replace(s,tiles=[replace(t,z=r[2]) for t,r in zip(s.tiles,corrected)])
