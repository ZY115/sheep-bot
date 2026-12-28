"""Recover constraints on a family of anonymous deals, never a server seed or implementation."""
from collections import Counter,defaultdict
from heapq import heappop, heappush
from itertools import combinations,permutations
from random import Random
from evidence import complete, save
from structure import heights


def rank_bands(z):
    seen = 0
    bands = {}
    for k,n in sorted(Counter(z).items()):
        bands[k] = (seen,seen+n-1)
        seen += n
    return bands


def displace(colors,axis):
    """Minimum max displacement if the source is a string of arbitrary monochrome triples.

    Ties within an observed layer have no order. Occurrences of one kind can be matched
    monotonically by uncrossing any two assignments. Hence each consecutive three
    occurrences of that kind must come from one source block. Intersect their intervals
    of acceptable source blocks, then solve unit-time interval scheduling by earliest
    deadline. At each target layer, sort source indices. If all fit the layer expanded by
    D, distinct integer indices guarantee each fits its own sorted target slot within D.
    """
    assert len(colors)==len(axis) and len(colors)%3==0
    bands = rank_bands(axis)
    groups = defaultdict(list)
    for c,k in zip(colors,axis):
        groups[c].append(k)
    units = []
    for c in sorted(groups):
        z = sorted(groups[c])
        assert len(z)%3==0
        for i in range(0,len(z),3):
            batch = z[i:i+3]
            lo = max(bands[u][0]-j for j,u in enumerate(batch))
            hi = min(bands[u][1]-j for j,u in enumerate(batch))
            units.append((lo,hi,c,batch))
    units.sort()

    def fit(d):
        next_job = 0
        queue = []
        order = []
        for i in range(len(units)):
            while next_job<len(units) and units[next_job][0]-d<=3*i:
                heappush(queue,(units[next_job][1],next_job))
                next_job+=1
            if not queue:return None
            deadline,j = heappop(queue)
            if deadline+d<3*i:return None
            order.append(j)
        return order

    l,r = -1,len(colors)
    while l+1<r:
        mid = (l+r)//2
        if fit(mid) is None:l = mid
        else:r = mid
    order = fit(r)
    assert order is not None
    # Re-create and audit one minimizing assignment without writing any coordinates to disk.
    seq = [(u,3*i+j,units[g][2]) for i,g in enumerate(order) for j,u in enumerate(units[g][3])]
    assert Counter((k,u) for u,_,k in seq)==Counter(zip(colors,axis))
    assert max(abs(j-i) for j,(_,i,_) in enumerate(sorted(seq)))==r
    spans = [z[2]-z[0] for _,_,_,z in units]
    return dict(min_max_displacement=r,minimum_max_layer_span=max(spans),
                min_total_span=sum(spans),groups=len(spans))


def regular_support(a):
    """Necessary structural support of the repository's dealReal assignment, given fixed geometry.

    This factors only the high-group constraints, not the choice of shape, finite RNG,
    actual code ordering, low-section dispersion or the probability of a draw.
    """
    h = heights(a)
    totals = Counter(a.values())
    n = len(a)
    kinds = len(totals)
    assert n%3==0
    q,r = divmod(n//3,kinds)
    quotas = [3*q]*kinds
    for k in range(r):quotas[k*kinds//r]+=3
    if sorted(totals.values())!=sorted(quotas):return []
    counts = [Counter(a[p] for p in a if h[p]==v) for v in sorted(set(h.values()),reverse=True)]
    candidates = [k for k in totals if all(t[k]%3==0 for t in counts)]
    out = []
    for size in range(kinds*2//5-1,kinds*2//5+2):
        needed = sum(quotas[:size])
        if needed>sum(sum(t.values())//3*3 for t in counts):
            out.append(dict(kinds=size,status='insufficient capacity for test'))
            continue
        possible = 0
        for names in combinations(candidates,size):
            if sorted(totals[k] for k in names)!=sorted(quotas[:size]):continue
            spare = needed
            for row in counts:
                mass = min(spare,sum(row.values())//3*3)
                if sum(row[k] for k in names)!=mass:break
                spare-=mass
            else:
                assert not spare
                possible+=1
        out.append(dict(kinds=size,needed=needed,possible_partitions=possible))
    return out


def verify_displacement():
    rng = Random(71)
    for _ in range(160):
        n = rng.randint(2,5)
        seq = [rng.randrange(3) for i in range(n)]
        real = [v for v in seq for j in range(3)]
        rng.shuffle(real)
        axis = sorted(rng.randrange(5) for j in real)
        groups = defaultdict(list)
        for j,k in enumerate(real):groups[k].append(axis[j])
        # Enumerate every possible source block order; no interval scheduling.
        best = len(real)
        for order in set(permutations(seq)):
            idx = Counter()
            dest = []
            for k in order:
                for z in range(3):
                    dest.append(groups[k][idx[k]])
                    idx[k]+=1
            loss = max(abs(i-j) for i,j in enumerate(sorted(range(len(real)),key=dest.__getitem__)))
            best = min(best,loss)
        assert displace(real,axis)['min_max_displacement']==best



def cuts(colors,axis):
    """All possible block ends at multiples of three, allowing arbitrary order within each layer."""
    n = len(axis)
    edges = {0,n}
    acc = Counter()
    for h in sorted(set(axis)):
        added = Counter(c for c,z in zip(colors,axis) if z==h)
        after = acc+added
        least = {k:3*((v+2)//3) for k,v in acc.items()}
        if all(after[k]>=t for k,t in least.items()):
            start = sum(least.values())
            end = sum(v//3*3 for v in after.values())
            edges.update(range(start,end+1,3))
        acc = after
    # All of these cuts can coexist. Within a layer, fill outstanding residues first,
    # then intact triples, then leave the next tail. The largest gap is unavoidable.
    sorted_edges = sorted(edges)
    return {'possible_interiors':sorted_edges[1:-1],
            'min_largest_chunk':max(y-x for x,y in zip(sorted_edges,sorted_edges[1:])),
            'fixed_widths':[w for w in range(3,n//2+1,3) if all(t in edges for t in range(w,n,w))]}


def verify_cuts():
    rng = Random(75)
    for _ in range(80):
        labels = [i//3 for i in range(9)]
        rng.shuffle(labels)
        axis = sorted(rng.randrange(4) for _ in labels)
        possible = set()
        for j in [3,6]:
            for subset in combinations(range(9),j):
                if max(axis[k] for k in subset)>min(axis[k] for k in range(9) if k not in subset):continue
                if not any(v%3 for v in Counter(labels[k] for k in subset).values()):
                    possible.add(j)
                    break
        assert sorted(possible)==cuts(labels,axis)['possible_interiors']


def describe(a):
    h = heights(a)
    return dict(high_section_support=regular_support(a),
                depth_chunks=cuts(list(a.values()),[p[2] for p in a]),
                height_chunks=cuts(list(a.values()),[1+max(h.values())-h[p] for p in a]),
                by_depth=displace(list(a.values()),[p[2] for p in a]),
                by_height=displace(list(a.values()),[1+max(h.values())-h[p] for p in a]))


if __name__=='__main__':
    verify_displacement()
    verify_cuts()
    output = {i:describe(a) for i,a in complete().items()}
    print(output)
    save('inverse',output)
