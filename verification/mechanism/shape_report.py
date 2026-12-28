"""Paired changes for synthetic deals only. Cluster across assignment families by shape."""
import argparse
import csv
from hashlib import sha256
import json
from math import comb, sqrt
from statistics import mean, stdev
from evidence import WORK, HERE, digest


def paired(x,y,binary):
    assert len(x)==len(y)>1
    gain = [b-a for a,b in zip(x,y)]
    m = mean(gain)
    r = 1.96*stdev(gain)/sqrt(len(gain))
    out = dict(n=len(gain),delta=m,ci95_normal=[m-r,m+r])
    if binary:
        up = gain.count(1)
        down = gain.count(-1)
        n = up+down
        assert gain.count(0)+n==len(gain)
        p = min(1.,2*sum(comb(n,j) for j in range(1+min(up,down)))/(2**n))
        out.update(won=up,lost=down,p_exact=p)
    return out


def table(dataset,names,pairs):
    folder = WORK/dataset
    build = json.loads((folder/'build.json').read_bytes())
    checked = json.loads((WORK/'checked.json').read_bytes())[dataset]
    assert checked['manifest']==build['manifest']==digest(folder/'manifest.csv')
    families = build['families']
    n = build['shapes']
    manifest = list(csv.DictReader((folder/'manifest.csv').read_text().splitlines()))
    assert len(manifest)==n*len(families)
    report = dict(dataset=dataset,build=build,rows=n,analyst=digest(HERE/'shape_report.py'),
                  note='Paired by shape. Overall uses one equal-family mean per shape. Unadjusted intervals.',
                  games={},paired={},metadata={})
    data = {}
    for name in names:
        assert name.isalnum() and name not in data
        src = WORK/'trials'/name
        meta = json.loads((src/'meta.json').read_bytes())
        assert meta['args']['dataset']==dataset and meta['args']['name']==name
        assert meta['manifest']==checked['manifest']
        assert (meta['rollouts'],meta['threads'],meta['jobs'],meta['millis'])==(240,1,16,0)
        rows = list(csv.DictReader((src/'games.csv').read_text().splitlines()))
        assert len(rows)==len(manifest)
        by = {k:[] for k in families}
        for i,(row,ref) in enumerate(zip(rows,manifest)):
            assert row['case']==ref['case']==str(i) and row['group']==ref['group']
            assert row['n']==ref['n'] and row['win'] in ('0','1')
            assert (row['win']=='1')==(int(row['left'])==0)
            seq = by[row['group']]
            assert int(ref['shape'])==len(seq)
            seq.append(int(row['win']))
        assert all(len(v)==n for v in by.values())
        report['games'][name] = dict(wins={k:sum(v) for k,v in by.items()},
                                     total=sum(map(sum,by.values())),games_sha256=digest(src/'games.csv'))
        by['all'] = [mean(v) for v in zip(*by.values())]
        report['metadata'][name] = meta
        data[name] = by
    for left,right in pairs:
        key = left+' -> '+right
        a,b = data[left],data[right]
        report['paired'][key] = {k:paired(a[k],b[k],k!='all') for k in a}
    return report


def save_report(name,t):
    assert name.isalnum()
    target = HERE/'results'/'matched'/(name+'.json')
    target.parent.mkdir(parents=True,exist_ok=True)
    raw = (json.dumps(t,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    assert b':\\\\' not in raw and b'/Users/' not in raw and b':/' not in raw
    if target.exists():assert target.read_bytes()==raw
    else:target.write_bytes(raw)
    print(name,digest(target))
    for k,r in t['games'].items():
        print(k,r['total'],*r['wins'].values())
    for k,r in t['paired'].items():
        print(k,*(round(100*v,2) for v in (r['all']['delta'],*r['all']['ci95_normal'])))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('dataset',choices=['sample','validate','confirm'])
    parser.add_argument('label')
    parser.add_argument('trials',nargs='+')
    parser.add_argument('--compare',nargs='+',default=[])
    a = parser.parse_args()
    comparisons = [v.split(',') for v in a.compare]
    result = table(a.dataset,a.trials,comparisons)
    save_report(a.label,result)
