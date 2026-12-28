"""Measure synthetic benchmark coverage independent of any outcomes or real labels."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from statistics import mean, median
import sys
from evidence import ROOT, save, digest

sys.path.insert(0,str(ROOT/'verification'/'foresight'))
from foundation import JOBS, WORK as FORESIGHT, paired, GROUPS, rows, SETS


def measures(cards,b):
    n = len(cards)
    s,_ = b.observe()
    order = sorted(range(n),key=lambda i:-cards[i][2])
    d = [0]*n
    h = [0]*n
    for i in order:
        d[i] = 1+max((d[j] for j,_ in b.above[i]),default=0)
    for i in reversed(order):
        h[i] = 1+max((h[j] for j in b.below[i]),default=0)
    assert all((d[i]==1)==(i in b.active) for i in order)
    result = {}
    for name,axis in [('d',d),('h',[1+max(h)-x for x in h])]:
        hist = Counter()
        start = 0
        all_triples = []
        residual = []
        first_count = 0
        first_top = 0
        for z in range(1,max(axis)+1):
            t = Counter(cards[i][3] for i in order if axis[i]==z)
            hist.update(t)
            k = sum(v//3 for v in t.values())
            all_triples.append(k)
            if start==z-1 and k==sum(t.values())//3:
                start += 1
            residual.append(sum(v%3 for v in hist.values()))
            if z==3:
                first_count = sum(hist.values())
                first_top = sum(v for k,v in hist.most_common(6))
        result[name+'_start'] = start
        result[name+'_groups'] = sum(all_triples)*3/n
        result[name+'_residual'] = mean(residual[:-1])
        result[name+'_six_share3'] = first_top/first_count
    colors = Counter(b.colors)
    lit = [t for t in s.tiles if t.lit]
    seen = Counter(t.kind for t in lit)
    result.update(n=n,types=len(colors),quota_range=max(colors.values())-min(colors.values()),
                  height=max(h),kinds=len(seen),positions=len(lit),visible=len(s.tiles),
                  unknown=sum(t.kind<0 for t in s.tiles),pile=max(t.pile for t in lit),
                  pile_count=sum(t.pile>0 for t in lit),
                  opening_slots=sum(c%3 for c in seen.values()),
                  top_neighbors=sum(cards[i][3]==cards[j][3] for i in b.active for j in b.active
                                    if i<j and max(abs(cards[i][0]-cards[j][0]),
                                                   abs(cards[i][1]-cards[j][1]))==8))
    return result


def one(arg):
    dataset,r = arg
    body = (FORESIGHT/dataset/(r['case']+'.txt')).read_bytes()
    assert sha256(body).hexdigest()==r['sha256']
    cards = [tuple(map(int,s.split())) for s in body.splitlines()]
    return r['group'],measures(cards,paired.Board(cards,0))


def summarize(data):
    vals = {}
    for k in data[0]:
        v = sorted(t[k] for t in data)
        vals[k] = [round(x,5) for x in [min(v),v[len(v)//10],median(v),v[len(v)*9//10],max(v)]]
    return dict(count=len(data),q0_10_50_90_100=vals,frequency={
        'quota_range_le3':sum(t['quota_range']<=3 for t in data),
        'starts_7_or_more':sum(t['h_start']>=7 for t in data),
        'starts_0':sum(t['h_start']==0 for t in data),
        'two_ge9':sum(t['pile_count']==2 and t['pile']>=9 for t in data),
        'opening_29':sum(t['positions']==29 for t in data),
        'opening_29_55to66':sum(t['positions']==29 and 55<=t['visible']<=66 for t in data),
        'total_lt219':sum(t['n']<219 for t in data)})


def main():
    p = argparse.ArgumentParser()
    p.add_argument('dataset',choices=('pilot','train'))
    args = p.parse_args()
    assert __debug__ and sys.platform=='win32' and JOBS==16
    folder = FORESIGHT/args.dataset
    cases = rows(folder)
    assert len(cases)==SETS[args.dataset][1]
    with ProcessPoolExecutor(JOBS) as pool:
        data = list(pool.map(one,((args.dataset,r) for r in cases),chunksize=12))
    groups = {g:summarize([v for u,v in data if g==u]) for g in GROUPS}
    groups['all'] = summarize([v for u,v in data])
    for g,v in groups.items():
        print(g,v['count'],list(v['frequency'].values()),flush=True)
    save('coverage_'+args.dataset,dict(data=args.dataset,manifest=digest(folder/'manifest.csv'),
                                      jobs=JOBS,projector=digest(ROOT/'verification/items/table.py'),
                                      groups=groups))


if __name__=='__main__':
    main()
