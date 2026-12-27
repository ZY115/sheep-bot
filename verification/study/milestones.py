"""Progress thresholds on archived geometric comparisons, using integers only."""
from pathlib import Path
import argparse
import csv
import gzip
import statistics
import io

HERE=Path(__file__).resolve().parent/'results/197-confirm'
PAIRS=((1,4),(1,2),(2,3),(3,4),(9,10),(19,20),(1,1))


def rows(tag,arm):
    with gzip.open(HERE/f'{tag}-{arm}.csv.gz','rt',encoding='utf-8-sig')as f:
        data={int(r['case']):tuple(int(r[k]) for k in ('n','steps','win')) for r in csv.DictReader(f)}
    assert all(0<step<=n and win==(step==n) for n,step,win in data.values())
    return data


def measure(tag):
    a,b=(rows(tag,arm) for arm in ('stock','candidate'))
    assert a.keys()==b.keys() and all(a[i][0]==b[i][0]for i in a)
    failures=[i for i in a if a[i][2]==b[i][2]==0]
    for scope,index in (('all',list(a)),('both_failed',failures)):
        change=[b[i][1]-a[i][1] for i in index]
        for top,bottom in PAIRS:
            def hits(x):return {i for i in index if x[i][1]*bottom>=x[i][0]*top}
            u,v=hits(a),hits(b)
            yield dict(dataset=tag,scope=scope,n=len(index),numerator=top,denominator=bottom,
                       stock=len(u),candidate=len(v),added=len(v-u),lost=len(u-v),
                       longer=sum(c>0 for c in change),earlier=sum(c<0 for c in change),
                       same_steps=change.count(0),median_change=statistics.median(change),
                       sum_change=sum(change))


def main(create):
    out=[row for tag in ('dev','hold','lock') for row in measure(tag)]
    f=io.StringIO(newline='')
    w=csv.DictWriter(f,fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
    data=f.getvalue().encode()
    dest=HERE/'milestones.csv'
    if create:
        with dest.open('xb')as z:z.write(data)
    assert dest.read_bytes()==data
    print('progress checks',len(out))
    for row in out:
        if row['dataset']=='lock'and (row['scope']=='all'or row['denominator']==1):
            print(row['scope'],row['numerator'],row['denominator'],row['stock'],row['candidate'],
                  row['added'],row['lost'],row['longer'],row['earlier'],row['same_steps'],row['median_change'])


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    cli=argparse.ArgumentParser()
    cli.add_argument('--create',action='store_true')
    main(cli.parse_args().create)
