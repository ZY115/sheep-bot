"""Independent proof check for deals with no legal start-to-finish order.

Track the cards in the *prefix*, in input order. Ignore all recorded
trajectories. Each step removes a possible last tap from this prefix.
Compute legal last taps afresh using geometry and counts, without the C++
incremental ready sets or trajectory bounds.
"""
import argparse
from pathlib import Path
from run import BASE,indexed,sha,rows
from record import write


def cut(deck):
    n=len(deck)
    groups={}
    covered=[0]*n
    for i,(x,y,z,t) in enumerate(deck):
        groups[t]=groups.get(t,0)|(1<<i)
        for j,(a,b,c,_) in enumerate(deck):
            if c>z and abs(x-a)<8 and abs(y-b)<8:
                # j would be before i in every forward play.
                covered[i]|=1<<j
    colors=list(groups.values())
    assert all(t.bit_count()%3==0 for t in colors)
    # Union the sets blocked by every 8-card chunk in the current prefix.
    tables=[]
    for base in range(0,n,8):
        table=[0]
        for idx in range(base,min(n,base+8)):
            table.extend([q|covered[idx] for q in table])
        tables.append(table)
    layer={(1<<n)-1}
    sizes=[]
    for depth in range(1,n+1):
        following=set()
        for prefix in layer:
            m=prefix
            blocked=0
            for table in tables:
                blocked|=table[m&255]
                m>>=8
            leads=prefix&~blocked
            counts=[(prefix&c).bit_count()%3 for c in colors]
            size=sum(counts)
            assert size<=6
            if size>=5:
                for c,r in zip(colors,counts):
                    if r==0:leads&=~c
            while leads:
                take=leads&-leads
                following.add(prefix^take)
                leads-=take
        layer=following
        sizes.append(len(layer))
        if not layer:return sizes
    raise ValueError('There is a legal order')


def audit(src,out):
    manifest=indexed(BASE/'pilot/manifest.csv')
    records=[]
    for s in src:
        for a in rows(BASE/s/'bounds.csv'):
            if int(a['hi'])!=0:continue
            i=int(a['case'])
            assert int(a['lo'])==-1
            path=BASE/f'pilot/{i}.txt'
            assert sha(path)==manifest[i]['sha256']
            cards=[tuple(map(int,v.split())) for v in path.read_text().splitlines()]
            trace=cut(cards)
            assert len(trace)==int(a['complete_layers']) and sum(trace)==int(a['states'])
            record=dict(case=i,group=manifest[i]['group'],n=len(cards),width=max(trace),states=sum(trace),
                        empty_after=len(trace),source=s,sha256=manifest[i]['sha256'])
            print(i,record['group'],len(trace),sum(trace),flush=True)
            records.append(record)
    assert len(records)==len({a['case'] for a in records}) and records and not out.exists()
    write(out,sorted(records,key=lambda x:x['case']))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('sources',nargs='+')
    args=p.parse_args()
    audit(args.sources,args.out)
