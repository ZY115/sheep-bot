"""Score symbolic hypotheses at first sight, without feeding future labels back into a frame."""
from collections import Counter, defaultdict
from dataclasses import replace
from itertools import combinations, product
from math import fsum, log, perm, comb
from random import Random
import argparse
from evidence import before_change, read_recent, save, digest, HERE
from theory import Expert, Point, normal, ordered, packet_sorted, quota_sorted


NAMES = ['uniform','balanced','recent','packet','adaptive','given_location']


def frame(s):
    idx = Counter()
    past = {}
    geometry = []
    for x,y,z,k in s['past']:
        idx[x,y]+=1
        past[x,y,idx[x,y]] = k
        geometry.append((x,y,3000-z))
    points = {}
    for t in sorted(s['tiles'],key=lambda t:(-t['z'],t['y'],t['x'])):
        x,y = t['x'],t['y']
        if x>=1000:continue
        idx[x,y]+=1
        rank = 1+max((d for u,v,d in geometry if abs(u-x)<8 and abs(v-y)<8),default=0)
        geometry.append((x,y,rank))
        if t['kind']>=0:
            key = x,y,idx[x,y]
            points[key] = Point(x,y,rank,t['pile']>0,t['kind']),bool(t['lit'])
    return past,points


def scores(p,k,seen,bar):
    # A single unknown category. Local labels unseen so far are exchangeable.
    u = [v for i,v in enumerate(p) if i in seen]
    if len(seen)<len(p):
        u.append(fsum(v for i,v in enumerate(p) if i not in seen))
    truth = p[k] if k in seen else u[-1]
    top = max(u)
    hit = (abs(truth-top)<1e-11)/sum(abs(x-top)<1e-11 for x in u)
    pairs = {j for j in bar if bar.count(j)==2}
    match = sum(p[j] for j in pairs)
    assert min(u)>0 and abs(sum(u)-1)<1e-8
    return (-log(truth),1-2*truth+fsum(x*x for x in u),hit,
            -log(p[k]),(match-int(k in pairs))**2)


def replay(plans,kind_count=15):
    expert = Expert(kind_count)
    known = {}
    confirmed = {}
    records = []
    for j,plan in enumerate(plans):
        # This forecast is committed before opening the *next* observation.
        prior = expert.prior() if j else None
        if j:seen = set(known.values())
        s = plan['situation']
        past,points = frame(s)
        assert all(known[p]==k for p,k in past.items())
        confirmed.update(past)
        for p,(t,lit) in points.items():
            if p in known:assert known[p]==t.k
            if lit:confirmed[p] = t.k
        todo = sorted(points.keys()-known.keys(),key=lambda p:(p[1],p[0],p[2]))
        targets = [points[key][0] for key in todo]
        located = []
        if j:
            located = [expert.location(prior,replace(q,k=-1)) for q in targets]
            for p,t,row in zip(todo,targets,located):
                forecasts = prior+[row[-1]]
                values = [scores(v,t.k,seen,prev_bar) for v in forecasts]
                records.append((p,t.k,j,points[p][1],values,len(set(prev_bar))<len(prev_bar)))
        for p,t in zip(todo,targets):
            assert 0<=t.k<kind_count
            known[p] = t.k
        expert.accept(targets,prior,located)
        prev_bar = list(s['bar'])
    # Later confirmation is a filter for sensitivity, never a feature.
    assert all(k==known[p] for p,k in confirmed.items())
    return [(p in confirmed,lit,values,h,j) for p,k,j,lit,values,h in records]


def summarize(rows):
    def assess(data):
        result = {'observations':len(data)}
        if not data:return result
        for name,all_scores in zip(NAMES,zip(*data)):
            v = [fsum(x)/len(data) for x in zip(*all_scores)]
            result[name] = dict(zip(['log_loss','brier','top1','log_loss_named','pair_brier'],
                                    [round(x,7) for x in v]))
        return result
    return {'all':assess([r for c,lit,r,h,j in rows]),
            'confirmed':assess([r for c,lit,r,h,j in rows if c]),
            'direct_bright':assess([r for c,lit,r,h,j in rows if lit]),
            'tray_pair':assess([r for c,lit,r,h,j in rows if h])}


def validation():
    # Independent enumeration of small finite urns and all high-quota name choices.
    for V in [(1,2,0),(3,1,4),(8,4,5),(11,1,0),(1,1,1)]:
        n = sum(V)
        total = [0.]*3
        for groups in range(9,22):
            q,r = divmod(groups,3)
            for high in combinations(range(3),r):
                deck = [3*(q+int(i in high)) for i in range(3)]
                p = 1/comb(3,r)
                for m,x in zip(deck,V):p*=perm(m,x)
                p/=perm(groups*3,n)
                for i in range(3):total[i]+=p*(deck[i]-V[i])/(groups*3-n)
        assert max(abs(a-b) for a,b in zip(normal(total),ordered(quota_sorted,V)))<1e-11
    for V in [(1,0),(0,3),(1,2),(3,2)]:
        n = sum(V)
        total = [0.,0.]
        for add in [0,1,3,6,12]:
            m = n//3+1+add
            for seq in product(range(2),repeat=m):
                deck = [3*seq.count(i) for i in range(2)]
                prob = 2.**(-m)*perm(deck[0],V[0])*perm(deck[1],V[1])/perm(3*m,n)
                for i in range(2):total[i]+=prob*(deck[i]-V[i])/(3*m-n)
        assert max(abs(a-b) for a,b in zip(normal(total),ordered(packet_sorted,V)))<1e-11
    rng = Random(63977)
    for k in [12,15,17]:
        names = rng.sample(range(k),k)
        e,f = Expert(k),Expert(k)
        for i in range(60):
            a,b = e.prior(),f.prior()
            assert all(abs(p[j]-q[names[j]])<1e-10 for p,q in zip(a,b) for j in range(k))
            t = Point(rng.randrange(40),rng.randrange(60),rng.randrange(16),False,-1)
            p,q = e.location(a,t),f.location(b,t)
            assert all(abs(x[j]-y[names[j]])<1e-10 for x,y in zip(p,q) for j in range(k))
            y = rng.randrange(k)
            e.accept([replace(t,k=y)],a,[p])
            f.accept([replace(t,k=names[y])],b,[q])
    print('Urn enumeration and label permutations verified',flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--field',action='store_true')
    args = p.parse_args()
    validation()
    if not args.field:return
    all_rows = []
    out = dict(source={f:digest(HERE/f) for f in ['theory.py','prequential.py','evidence.py']})
    for i,events in read_recent().items():
        rows = replay(before_change(events))
        out[i] = summarize(rows)
        print(i,len(rows),[out[i]['all'][k]['log_loss'] for k in NAMES],flush=True)
        all_rows.extend(rows)
    out['descriptive'] = summarize(all_rows)
    print(out['descriptive']['confirmed'])
    save('forecast_audit',out)


if __name__=='__main__':
    main()
