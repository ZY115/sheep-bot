"""Compare two public observation models with board as the sampling unit."""
from pathlib import Path
import gzip
import csv
import hashlib
import json
import statistics as st
from collections import Counter
from itertools import zip_longest

RESULTS=Path(__file__).resolve().parent/'results'
A=RESULTS/'194-fresh'
B=RESULTS/'208-visible'


def get(folder,stem):
    raw=gzip.decompress((folder/(stem+'-games.csv.gz')).read_bytes())
    spec=json.loads((folder/(stem+'-report.json')).read_bytes())
    assert hashlib.sha256(raw).hexdigest()==spec['games.csv']
    table=csv.DictReader(raw.decode('utf-8-sig').splitlines())
    keys=[key[:-5]for key in table.fieldnames if key.endswith('_left') and key!='relay3a/0_left']
    assert len(keys)==5
    return keys,table


def main():
    keys,first=get(A,'panel6')
    order,last=get(B,'panel9')
    assert order==keys
    counts={k:Counter() for k in keys}
    delta=[]
    for i,(a,b) in enumerate(zip_longest(first,last)):
        assert a and b and a['case']==b['case']==str(i) and a['n']==b['n']
        for r in (a,b):
            for tag in ('_left','_hash'):
                assert r['relay3a/0'+tag]==r['duet2/4000'+tag]
        total=0
        for k in keys:
            label=k+'_left'
            saved=int(b[label]=='0')-int(a[label]=='0')
            counts[k][saved]+=1
            total+=saved
        delta.append(total*100/len(keys))
    n=len(delta)
    assert n==65536
    with (B/'sensor.csv').open(encoding='utf-8-sig') as f:
        ref={r['label']:r for r in csv.DictReader(f)}
    for k,c in counts.items():
        assert c[1]==int(ref[k]['added']) and c[-1]==int(ref[k]['dropped'])
    mean=st.fmean(delta)
    width=1.96*st.stdev(delta)/n**.5
    print('deals',n,'weights',len(keys))
    print('more',sum(x>0 for x in delta),'less',sum(x<0 for x in delta),'equal',delta.count(0))
    print('point difference and exploratory interval',mean,mean-width,mean+width)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Use assertions')
    main()
