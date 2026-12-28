"""Structural summaries. Depth from exposed side, height from foundation."""
from collections import Counter
from itertools import combinations


def heights(a):
    h = {}
    for x,y,d in sorted(a,key=lambda p:-p[2]):
        h[x,y,d] = 1+max((v for (i,j,q),v in h.items() if q>d and abs(x-i)<8 and abs(y-j)<8),
                         default=0)
    return h


def components(a):
    graph = {p:{q for q in a if max(abs(p[0]-q[0]),abs(p[1]-q[1]))<8} for p in a}
    parts = []
    left = set(a)
    while left:
        seen = {min(left)}
        front = seen
        while front:
            front = set().union(*(graph[p] for p in front))-seen
            seen |= front
        left -= seen
        parts.append(seen)
    return sorted(parts,key=lambda t:-len(t))


def shape(a):
    points = sorted(a)
    h = heights(a)
    mid = min(t[0] for t in a)+max(t[0] for t in a)
    depth = [t[2] for t in points]
    height = [1+max(h.values())-h[t] for t in points]
    edges = dict(blocker=[], offset=[], mirror=[], neighbors=[], repeat=[])
    for j,k in combinations(range(len(points)),2):
        x,y,z = points[j]
        u,v,w = points[k]
        radius = max(abs(x-u),abs(y-v))
        if abs(z-w)==1 and radius<8:
            edges['blocker'].append((j,k))
            if radius==1:edges['offset'].append((j,k))
        if z==w and x+u==mid and y==v:edges['mirror'].append((j,k))
        if z==w and radius==8:edges['neighbors'].append((j,k))
        if x==u and y==v and abs(z-w)==2:edges['repeat'].append((j,k))
    return points,dict(depth=depth,height=height),{s:v for s,v in edges.items() if v}


def direct(c,axes,edges):
    out = {}
    for tag,axis in axes.items():
        hist = Counter(zip(c,axis))
        out[tag+'_pairs'] = sum(n*(n-1)//2 for n in hist.values())
        out[tag+'_triples'] = sum(n//3 for n in hist.values())
        out[tag+'_residual'] = sum(sum(j%3 for j in Counter(
            k for k,t in zip(c,axis) if t<=level).values()) for level in range(1,max(axis)))
    for tag,pairs in edges.items():
        out[tag] = sum(c[i]==c[j] for i,j in pairs)
    return out


def alignment(a):
    points,axes,edges = shape(a)
    kinds = [a[t] for t in points]
    result = direct(kinds,axes,edges)
    for name,axis in axes.items():
        counts = []
        for level in range(1,max(axis)+1):
            c = Counter(k for k,z in zip(kinds,axis) if level==z)
            size = sum(c.values())
            slots = sum(n%3 for n in c.values())
            counts.append((size,slots))
        result[name+'_sizes_and_residue'] = counts
        result[name+'_max_triples'] = sum(n//3 for n,_ in counts)
        result[name+'_start_saturated'] = next((i for i,(n,r) in enumerate(counts) if n%3!=r),len(counts))
    return result
