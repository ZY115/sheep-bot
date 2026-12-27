"""Cross-check negative colour projections with single-tile forward BFS."""
from run import indexed, BASE, rows, sha
from record import write
import argparse
from pathlib import Path


def components(deck):
    colors=set(t for x,y,z,t in deck)
    out={t:{t} for t in colors}
    for x,y,z,t in deck:
        for a,b,c,u in deck:
            if z>c and abs(x-a)<8 and abs(y-b)<8:out[t].add(u)
    for r in colors:
        for t in colors:
            if r in out[t]:out[t]|=out[r]
    groups={tuple(sorted(u for u in out[t] if t in out[u])) for t in colors}
    return sorted(groups,key=lambda g:-len(out[g[0]]))


def exhaust(cards,limit):
    # Integer set includes just the cards still in play. Its complement
    # identifies the tray count per suit even with a supplied prefix.
    colors={}
    block=[]
    for x,y,z,t in cards:
        colors[t]=colors.get(t,0)|(1<<len(block))
        block.append(sum(1<<i for i,(a,b,c,_) in enumerate(cards)
                         if z>c and abs(x-a)<8 and abs(y-b)<8))
    types=list(colors.values())
    tables=[]
    for k in range(0,len(block),8):
        tab=[0]
        for v in block[k:k+8]:
            tab.extend([a|v for a in tab])
        tables.append(tab)
    layer={(1<<len(cards))-1}
    states=0
    peak=0
    for d in range(1,len(cards)+1):
        peak=max(peak,len(layer))
        states+=len(layer)
        following=set()
        for left in layer:
            m=left;disabled=0
            for table in tables:
                disabled|=table[m&255]
                m>>=8
            can=left&~disabled
            counts=[(-(left&u).bit_count())%3 for u in types]
            size=sum(counts)
            assert size<=6
            if size==6:
                for u,r in zip(types,counts):
                    if r!=2:can&=~u
            while can:
                low=can&-can
                can-=low
                following.add(left^low)
        if not following:return dict(steps=d,states=states,width=peak)
        if len(following)>limit:return None
        layer=following
    return None


def check(src,limit):
    manifest=indexed(BASE/'pilot/manifest.csv')
    result=[]
    for row in rows(BASE/src/'bounds.csv'):
        k=int(row['hi'])
        i=int(row['case'])
        file=BASE/'pilot'/f'{i}.txt'
        assert sha(file)==manifest[i]['sha256']
        deck=[tuple(map(int,l.split())) for l in file.read_text().splitlines()]
        removed={int(r['judge']) for r in rows(BASE/'direct-trace'/f'{i}.taps.csv')[:k]}
        assert len(removed)==k
        remaining=[c for j,c in enumerate(deck) if j not in removed]
        for group in components(remaining):
            part=[r for r in remaining if r[3] in group]
            note=exhaust(part,limit)
            print(i,k,group,len(part),note,flush=True)
            if note is not None:
                result.append(dict(case=i,cut=k,group=manifest[i]['group'],projection=' '.join(map(str,group)),
                                   n=len(part),sha256=manifest[i]['sha256'],**note))
                break
        else:raise AssertionError('no exhausted part')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('src')
    p.add_argument('out',type=Path)
    p.add_argument('--width',type=int,default=1500000)
    a=p.parse_args()
    assert not a.out.exists()
    write(a.out,check(a.src,a.width))
