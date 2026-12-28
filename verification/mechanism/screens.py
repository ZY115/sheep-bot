"""Derive anonymous observation constraints in memory only. Synthetic alternatives stay local."""
from collections import Counter,defaultdict
from itertools import combinations
from evidence import read_recent,before_change,read_state,partial,save,digest,HERE
from prequential import frame


def overlap(p,q):
    return max(abs(p[0]-q[0]),abs(p[1]-q[1]))<8


def locate(graph):
    keys = Counter()
    out = {}
    for x,y,d in sorted(graph):
        keys[x,y]+=1
        out[x,y,keys[x,y]]=d
    return out


def board(s):
    past,faces=frame(s)
    counts=Counter(p[:2] for p in past)
    tiles={}
    for t in sorted(s['tiles'],key=lambda t:(-t['z'],t['y'],t['x'])):
        if t['x']>=1000:continue
        q=t['x'],t['y']
        counts[q]+=1
        tiles[(*q,counts[q])]=t
    return past,tiles


def collect(plans,g):
    levels=locate(g)
    names={}
    proposed=defaultdict(set)
    ties=set()
    pile=set()
    bottoms=set()
    taken=set()
    history=[]
    unknown=set()
    for e in plans:
        s=e['situation']
        past,tiles=board(s)
        taken.update(past)
        for q,t in tiles.items():
            if t['kind']>=0:assert names.setdefault(q,t['kind'])==t['kind']
            else:unknown.add(q)
            if t['pile']>0:
                for j in range(t['pile']+1):pile.add((q[0],q[1]-j,1))
            if t['pile']==-1:bottoms.add(q)
        for q,k in past.items():assert names.setdefault(q,k)==k
        for p,q in combinations(tiles,2):
            if not overlap(p,q):continue
            a=tiles[p]['z']
            b=tiles[q]['z']
            if a==b:ties.add(tuple(sorted([p,q])))
            else:proposed[min(p,q),max(p,q)].add((p,q) if a>b else (q,p))
        history.append((set(past),{p for p,t in tiles.items() if t['lit']},set(tiles)))
    for p,d in levels.items():
        assert g[p[:2]+(d,)]==names[p]
    return dict(levels=levels,names=names,proposed=proposed,ties=ties,pile=pile,bottoms=bottoms,taken=taken,
                history=history,all=set(names)|unknown)


def solve_geometry(groups,extra=()):
    depths={}
    conflicts=0
    for g in groups:
        for p,h in g['levels'].items():conflicts+=depths.setdefault(p,h)!=h
    vertices=set.union(*(g['all']|g['pile'] for g in groups))|set(extra)
    orders=defaultdict(set)
    ties=set()
    for g in groups:
        for pair,m in g['proposed'].items():orders[pair].update(m)
        ties.update(g['ties'])
    edges=defaultdict(set)
    free=[]
    wrong=different=0
    for p,q in combinations(sorted(vertices),2):
        if not overlap(p,q):continue
        ab=orders[p,q]
        different+=len(ab)>1
        a,b=depths.get(p),depths.get(q)
        if a and b:
            if a==b:conflicts+=1
            x,y=(p,q) if a<b else (q,p)
        elif a or b:x,y=(p,q) if a else (q,p)
        elif p in set.union(*(g['pile'] for g in groups)) and q in set.union(*(g['pile'] for g in groups)):
            x,y=(p,q) if p[1]>q[1] else (q,p)
        elif len(ab)==1:x,y=next(iter(ab))
        elif p[:2]==q[:2]:x,y=p,q
        else:
            free.append((p,q))
            continue
        wrong+=sum(t!=(x,y) for t in ab)
        edges[y].add(x)
    order={}
    while len(order)<len(vertices):
        added=[p for p in vertices if p not in order and edges[p]<=order.keys()]
        if not added:break
        for p in added:order[p]=1+max((order[q] for q in edges[p]),default=0)
    stats=dict(locations=len(vertices),hard=len(depths),depth_disagree=conflicts,
               relative_disagree=different,conflicts=wrong,ties=len(ties),free=len(free),
               unresolved=len(vertices)-len(order),wrong_depth=sum(order.get(p)!=d for p,d in depths.items()))
    return order,edges,free,stats


def observations():
    games=read_recent()
    maps,_=partial(games)
    return {i:collect(list(before_change(games[i])),g) for i,g in maps.items()}


def check_masks(group,order):
    above={p:{q for q in order if order[q]<d and overlap(q,p)} for p,d in order.items()}
    extra=missing=0
    ever=set()
    for past,bright,seen in group['history']:
        predicted={p for p,parents in above.items() if p not in past and parents<=past}
        missing+=len(bright-predicted)
        extra+=len(predicted-bright)
        ever.update(predicted-bright)
    return dict(missing=missing,extra=extra,different=len(ever))


if __name__=='__main__':
    groups=observations()
    for i,g in [*groups.items(),(0,None)]:
        selected=[g] if i else list(groups.values())
        order,edges,free,stats=solve_geometry(selected)
        print(i,stats)
        print([check_masks(t,order) for t in selected])
