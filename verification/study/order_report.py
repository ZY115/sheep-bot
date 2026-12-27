"""Post-hoc correctness of overlap directions on generated scenes."""
import argparse
from collections import Counter
from pathlib import Path
import csv
import json
from layer_log import samples,edges,sha,fixed
from order2 import analyze


def report(path,name):
    totals=Counter()
    errors=Counter()
    n=0
    ambiguous=Counter()
    for game,step,frame,seen,actual in samples(path):
        n+=1
        new=fixed(frame)
        diagnostic=list(analyze(new))
        expected,prior=edges(frame,actual)
        expected,now=edges(new,actual)
        count=0
        for e in diagnostic:
            i,j=e.upper,e.lower
            if (i,j) not in expected and (j,i) not in expected:continue
            count+=1
            miss=(i,j)not in expected
            for key in ('all',e.covered,'rank-difference-'+str(min(4,e.delta)) if e.ambiguous else 'fixed',
                        'uncertain' if e.ambiguous else 'certain-by-area-or-order'):
                totals[key]+=1
                errors[key]+=miss
            if e.ambiguous:ambiguous[game,step]+=1
        assert count==len(expected)
        totals['raw']+=count
        errors['raw']+=len(expected-prior)
        assert len(expected-now)==sum((e.lower,e.upper)in expected for e in diagnostic)
    rows=[dict(data=name,category=k,contacts=total,wrong=errors[k])for k,total in sorted(totals.items())]
    print(name,n,totals['all'],errors['raw'],errors['all'],totals['uncertain'],errors['uncertain'])
    return rows,dict(frames=n,frames_with_uncertainty=len(ambiguous),
                     counts=dict(Counter(ambiguous.values())),cache=sha(path))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('source',type=Path,nargs=2)
    a=p.parse_args()
    data=[]
    info={}
    for file,name in zip(a.source,('dev','pilot-first320')):
        rows,info[name]=report(file,name)
        data+=rows
    a.out.mkdir(exist_ok=False)
    (a.out/'stats.json').write_text(json.dumps(info,indent=2,sort_keys=True)+'\n')
    with (a.out/'directions.csv').open('x',newline='')as f:
        writer=csv.DictWriter(f,list(data[0]))
        writer.writeheader()
        writer.writerows(data)
