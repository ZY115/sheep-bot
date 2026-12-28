"""Frozen, permutation-equivariant reference forecasts. No fitting, labels or board lookups."""
from collections import Counter
from functools import lru_cache
from math import exp, fsum, lgamma, log, comb, factorial
from dataclasses import dataclass


@dataclass(frozen=True)
class Point:
    x:int
    y:int
    rank:int  # lower bound on exposure depth at first observation
    pile:bool
    k:int


def normal(a):
    s = fsum(a)
    assert s>0
    return tuple(x/s for x in a)


def mix(rows,weights):
    w = normal(weights)
    return tuple(fsum(p*x for p,x in zip(w,col)) for col in zip(*rows))


def counts(entries,k):
    total = Counter(p.k for p in entries)
    return tuple(total[i] for i in range(k))


def descending(n,v):
    return lgamma(n+1)-lgamma(n-v+1) if n>=v else -float('inf')


@lru_cache(50000)
def quota_sorted(v):
    """Exact marginalization for the balanced urn hypothesis, incl. unknown bag size.

    Prior is uniform on total triples from 3*K through 7*K. Which names receive
    one extra group is uniform conditional on the size. Coefficients at x^r give
    the likelihood for r names receiving that extra group. Propagate a second
    set of coefficients for the indicator of each extra assignment.
    """
    k,n = len(v),sum(v)
    terms,logs = [],[]
    for q in range(3,8):
        if max(v)>3*q+3:continue
        den = 0.
        weights = [1.]
        moments = []
        for j,t in enumerate(v):
            high = descending(3*q+3,t)
            den += high
            low = exp(descending(3*q,t)-high)
            def inc(a):
                return [low*b+c for b,c in zip(a+[0.],[0.]+a)]
            moments = [inc(a) for a in moments]+[[0.]+weights]
            weights = inc(weights)
        for r in range(1 if q==7 else k):
            size = 3*(q*k+r)
            if size<=n or not weights[r]:continue
            logs.append(den+log(weights[r])-log(comb(k,r))-descending(size,n))
            vals = [(3*q+3*a[r]/weights[r]-t)/(size-n) for t,a in zip(v,moments)]
            assert min(vals)>-1e-10 and abs(sum(vals)-1)<1e-9
            terms.append([max(0.,u) for u in vals])
    if not terms:
        return normal([3*((max(v)+3)//3)-t for t in v])
    return mix(terms,[exp(x-max(logs)) for x in logs])


def ordered(func,v):
    ids = sorted(range(len(v)),key=v.__getitem__)
    r = func(tuple(v[j] for j in ids))
    out = [0.]*len(v)
    for i,p in zip(ids,r):out[i] = p
    return tuple(out)


def conv(a,b,cap):
    out = [0.]*(min(cap,len(a)+len(b)-2)+1)
    for i,x in enumerate(a):
        if x:
            for j,y in enumerate(b[:len(out)-i]):
                if y:out[i+j] += x*y
    return out


@lru_cache(30000)
def packet_sorted(v):
    """Next label in a partially seen urn of anonymous triples.

    Assign iid uniform colors to g triples and then permute the cards. The
    likelihood for m triples of a given color with t sightings has factor
    (3m falling t)/m!. Mix over several unknown local packet sizes.
    """
    k,n = len(v),sum(v)
    cap = n//3+1+12
    rows = []
    for t in v:
        rows.append([comb(3*j,t)*factorial(t)/factorial(j) if 3*j>=t else 0.
                     for j in range(cap+1)])
    prefixes = [[1.]]
    for row in rows:prefixes.append(conv(prefixes[-1],row,cap))
    suffix = [1.]
    second = []
    for i in reversed(range(k)):
        rest = conv(prefixes[i],suffix,cap)
        moment = [x*(3*j-v[i]) for j,x in enumerate(rows[i])]
        second.append(conv(rest,moment,cap))
        suffix = conv(rows[i],suffix,cap)
    p,weights = [],[]
    for add in [0,1,3,6,12]:
        g = n//3+1+add
        z = prefixes[-1][g]
        if not z:continue
        row = [a[g]/z/(3*g-n) for a in reversed(second)]
        assert abs(sum(row)-1)<1e-9
        p.append(row)
        weights.append(log(z)+lgamma(g+1)-g*log(k)-descending(3*g,n))
    if not p:return (1/k,)*k
    return mix(p,[exp(x-max(weights)) for x in weights])


def product(q,p):
    return normal([x*(y+1e-6) for x,y in zip(q,p)]) if max(q)>0 else p


class Expert:
    def __init__(self,k):
        self.k = k
        self.flat = (1/k,)*k
        self.pre = [1/4]*4
        self.spatial = [1/5]*5
        self.history = []

    def prior(self):
        """Before learning whether or where the next tile becomes readable."""
        v = counts(self.history,self.k)
        quota = mix([ordered(quota_sorted,v),self.flat],[.97,.03])
        local = counts(self.history[-24:],self.k)
        recent = normal([t+1 for t in local])
        packets = ordered(packet_sorted,local)
        arms = [self.flat,quota,product(recent,quota),product(packets,quota)]
        arms = [mix([p,self.flat],[.98,.02]) for p in arms]
        return arms+[mix(arms,self.pre)]

    def location(self,prior,q):
        """Optional conditional version. Location of new tile only; its label is never an input."""
        assert q.k==-1
        near = sorted(self.history,key=lambda t:(
            2*abs(t.rank-q.rank)+(t.pile!=q.pile)*4+
            max(abs(t.x-q.x),abs(t.y-q.y))/12,t.y,t.x))[:24]
        level = sorted(self.history,key=lambda t:(
            abs(t.rank-q.rank),t.pile!=q.pile,-t.rank,t.y,t.x))[:24]
        local = counts(near,self.k)
        count = counts(level,self.k)
        ps = [prior[-1]]
        for evidence in (local,count):
            for row in [normal([x+1 for x in evidence]),ordered(packet_sorted,evidence)]:
                ps.append(mix([product(row,prior[1]),self.flat],[.95,.05]))
        return ps+[mix(ps,self.spatial)]

    @staticmethod
    def updated(weights,batch):
        if not batch:return weights
        # One likelihood update per frame. No answer from this frame can change another prediction in it.
        z = [log(w)+.5*fsum(log(row[i][k]) for row,k in batch) for i,w in enumerate(weights)]
        w = normal([exp(x-max(z)) for x in z])
        return [.99*x+.01/len(w) for x in w]

    def accept(self,batch,old,located):
        if old is not None:
            self.pre = self.updated(self.pre,[(old,p.k) for p in batch])
            self.spatial = self.updated(self.spatial,[(row,p.k) for row,p in zip(located,batch)])
        self.history.extend(batch)
