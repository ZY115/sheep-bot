"""Finite deck combinatorics. No fitted parameters. Exploratory diagnostics, not an iid sample."""
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from itertools import combinations
from math import comb, exp, log
from evidence import complete, partial, read_recent, prefix, save


def hyper_tail(n,k,m,w):
    """P[X>=w] for m positions drawn without replacement, k out of n belong to a fixed set."""
    assert n>=m>=0 and 0<=k<=n
    return Fraction(sum(comb(k,i)*comb(n-k,m-i) for i in range(max(w,0,m-(n-k)),min(k,m)+1)),
                    comb(n,m))


def scan_depletion(a):
    """Scan prefixes by structural depth and groups by size. Union bound over all sets & cuts."""
    c = Counter(a.values())
    n = len(a)
    choices = sorted({p[2] for p in a})[:-1]
    tests = len(choices)*(len(c)-1)
    best = []
    for d in choices:
        b = prefix(a,d)
        f = Counter(b.values())
        peak = 0
        for k,group in enumerate(sorted(f.values(),reverse=True),1):
            if k==len(c):
                break
            peak += group
            cap = sum(sorted(c.values(),reverse=True)[:k])
            p = hyper_tail(n,cap,len(b),peak) * comb(len(c),k)
            best.append((p,d,k,peak,cap,len(b)))
    p,d,k,peak,cap,m = min(best)
    return dict(depth=d, kinds=k, top_count=peak, max_possible_total=cap, positions=m,
                bound_all_depths_and_k=min(1.,float(p*tests)))


def value(j,c,metric):
    return {'residue':j%3, 'exhausted':int(j==c), 'absent':int(j==0),
            'polar':int(j==0 or j==c), 'pairs':j*(j-1)//2}[metric]


@lru_cache(maxsize=36)
def distribution(deck,metric):
    """All (prefix length, statistic) numerators under fixed-count uniform placement."""
    weights = {(0,0):1}
    for c in deck:
        nxt = defaultdict(int)
        terms = [(j,value(j,c,metric),comb(c,j)) for j in range(c+1)]
        for (n,k),a in weights.items():
            for j,d,b in terms:
                nxt[n+j,k+d] += a*b
        weights = nxt
    by_size = defaultdict(Counter)
    for (n,k),v in weights.items():
        by_size[n][k] = v
    assert all(sum(r.values())==comb(sum(deck),n) for n,r in by_size.items())
    return by_size


def prefix_scan(a):
    totals = Counter(a.values())
    deck = tuple(sorted(totals.values()))
    # Exclude trivial all-deck position. Every other layer boundary is tested.
    depths = sorted({k[2] for k in a})[:-1]
    out = {}
    metrics = ['residue','exhausted','absent','polar']
    for metric in metrics:
        law = distribution(deck,metric)
        scores = []
        for d in depths:
            c = Counter(prefix(a,d).values())
            m = sum(c.values())
            observed = sum(value(c[k],t,metric) for k,t in totals.items())
            p = Fraction(sum(j for u,j in law[m].items()
                             if (u<=observed if metric=='residue' else u>=observed)),comb(len(a),m))
            scores.append((p,d,m,observed))
        p,d,m,u = min(scores)
        out[metric] = dict(depth=d,n=m,statistic=u,one_cut=float(p),
                           bonferroni_board=min(1.,float(p*len(depths)*len(metrics))))
    out['concentration'] = scan_depletion(a)
    return out


def chernoff(m,w,p):
    q = w/m
    if q<=p:return 1.
    logratio = (0 if q==1 else (1-q)*log((1-q)/(1-p)))+q*log(q/p)
    return exp(-m*logratio)


def balanced(n,k):
    # 15 symbols, complete triples and at most one triple difference in their quotas.
    q,r = divmod(n//3,15)
    return 3*(q*k+min(r,k))


def envelope(m,w,k,min_size=0,cutoff=1200):
    """Conservative over arbitrarily large balanced decks. No assumption of equal N across games."""
    if w==0 or w/m <= k/15:
        return 1.,None
    n0 = 3*((max(m,min_size,45)+2)//3)
    options = [(float(hyper_tail(n,balanced(n,k),m,w)),n) for n in range(n0,cutoff+1,3)]
    worst,n = max(options,default=(0.,None))
    # k most numerous types' fraction <= k/15 + 3*k*(1-k/15)/N.
    p_max = k/15+3*k*(1-k/15)/(cutoff+3)
    beyond = chernoff(m,w,p_max)
    if beyond>worst:worst,n = beyond,'tail'
    return min(1.,comb(15,k)*worst),n


def donor(source,target,k=6):
    """Donor geometry chosen using a different attempt; unobserved targets contribute zero.

    T = number of cards of the k most frequent types inside the whole donor mask.
    The reported count is <= true T regardless of adaptive revealing or stopping.
    Do not condition on how much of this mask happened to be observed.
    """
    common = source.keys() & target.keys()
    c = Counter(target[p] for p in common)
    w = sum(sorted(c.values(),reverse=True)[:k])
    m = len(source)
    # Skip weak tests only when they cannot change a minimum. Full multiplicity is retained.
    if w/m < .60:
        return dict(mask=m, observed=len(common), lower_count=w, bound=1.0)
    p, regime = envelope(m,w,k)
    return dict(mask=m,observed=len(common),lower_count=w,bound=p,max_regime=regime)


def comparisons(maps):
    # Only earlier geometries can define a mask for subsequent observations.
    rows = {f'{i}->{j}':donor(maps[i],maps[j]) for i,j in combinations(sorted(maps),2)}
    key = min(rows,key=lambda pair: rows[pair]['bound'])
    hit = rows[key]
    # Extra factors for exploratory choice among k=1..14, both directions.
    factor = len(rows)*2*14
    return {'directed':rows,'most_extreme':key,'factor':factor,
            'error_sensitivity':[{'possible_errors':e,'upper':min(1.,factor*
                envelope(hit['mask'],max(0,hit['lower_count']-e),6)[0])} for e in [0,1,3,5,10]],
            'finite_sizes':{n:{'cap_six':balanced(n,6),
                'raw_after_type_selection':min(1.,float(comb(15,6)*
                    hyper_tail(n,balanced(n,6),hit['mask'],hit['lower_count'])))}
                for n in [210,225,234,237,243,246,252,270,288,315,360,450,600]}}


def check():
    for deck in [(3,3,3),(3,6,3)]:
        labels = [k for k,c in enumerate(deck) for _ in range(c)]
        for metric in ['absent','exhausted','polar','residue','pairs']:
            dist = distribution(deck,metric)
            for d in range(len(labels)+1):
                actual = Counter()
                for combo in combinations(range(len(labels)),d):
                    c = Counter(labels[i] for i in combo)
                    actual[sum(value(c[k],n,metric) for k,n in enumerate(deck))]+=1
                assert actual==dist[d]
    assert hyper_tail(9,3,4,2)==Fraction(3*15+6,126)
    for n in range(45,800,3):
        for k in range(1,15):
            assert balanced(n,k)*15 <= n*k+3*k*(15-k)


if __name__=='__main__':
    check()
    analysis = {}
    for i,a in complete().items():
        analysis[i] = prefix_scan(a)
        print(i,analysis[i],flush=True)
    maps,_ = partial(read_recent())
    analysis['donor_masks'] = comparisons(maps)
    print(analysis['donor_masks'],flush=True)
    save('bounds',analysis)
