"""Post-game certificates for a changed first action, no feedback into play.

After a winning and a losing replay, keep an actual prefix of the losing one.
Use the order of the winning route as a guide. A small sliding window permits
rearrangement of the remaining cards, respecting all covers and tray limits.
A timeout, an empty window or a failed splice can only return unknown.
"""
import argparse
import collections
import json
import os
from pathlib import Path
import subprocess
from record import BASE,sha,indexed,write,readset
from diagnose import check_path


class Repair:
    def __init__(self,deck,winner,loser):
        check_path(deck,winner,True)
        check_path(deck,loser,False)
        self.deck,self.win,self.loss=deck,winner,loser
        self.n=len(deck)
        order={x:j for j,x in enumerate(winner)}
        self.initial=(1<<self.n)-1
        self.face=[deck[i][3]for i in winner]
        self.parents=[]
        for q,i in enumerate(winner):
            a,b,c,_=deck[i]
            self.parents.append(sum(1<<j for j in range(q) if deck[winner[j]][2]>c and
                    abs(a-deck[winner[j]][0])<8 and abs(b-deck[winner[j]][1])<8))
        self.prefix=[(self.initial,(0,)*32,0)]
        for i in loser:
            left,c,h=self.prefix[-1]
            j=order[i]
            assert left>>j&1 and not self.parents[j]&left
            t=self.face[j]
            d=list(c)
            d[t]=(d[t]+1)%3
            self.prefix.append((left^(1<<j),tuple(d),sum(d)))

    def direct(self,k):
        left,c,h=self.prefix[k]
        d=list(c)
        while left:
            x=left&-left
            t=self.face[x.bit_length()-1]
            h+=-2 if d[t]==2 else 1
            if h>=7:return False
            left^=x
            d[t]=(d[t]+1)%3
        return h==0

    def connect(self,k,width,limit):
        left,c,h=self.prefix[k]
        path=list(self.loss[:k])
        d=list(c)
        seen=set()
        def search(rem,held):
            if not rem:return held==0
            if rem in seen or len(seen)>=limit:return False
            seen.add(rem)
            # Count by donor positions, ignoring cards already taken.
            available=rem
            for _ in range(width):
                if not available:break
                bit=available&-available
                available^=bit
                i=bit.bit_length()-1
                t=self.face[i]
                if self.parents[i]&rem or (held==6 and d[t]!=2):continue
                path.append(self.win[i])
                delta=-2 if d[t]==2 else 1
                d[t]+=delta
                if search(rem^bit,held+delta):return True
                d[t]-=delta
                path.pop()
            return False
        ok=search(left,h)
        if ok:
            assert path[:k]==self.loss[:k]
            check_path(self.deck,path,True)
        return (path if ok else []),len(seen)

    def swap(self,k):
        x,y=self.win[k-1],self.loss[k-1]
        path=[y if z==x else x if z==y else z for z in self.win]
        try:
            check_path(self.deck,path,True)
        except AssertionError:
            return []
        assert path[:k]==self.loss[:k]
        return path


def trial(r,paths,deck):
    i=int(r['case'])
    a,b=[list(map(int,l.split()))for l in (paths/f'{i}.local').read_text().splitlines()]
    for game,side in [(a,'old'),(b,'new')]:
        v=0
        for x in game:v=(v*0x9E3779B97F4A7C15+x+1)%2**64
        assert str(v)==r[side+'_path'] and str(len(game))==r[side+'_steps']
    change=int(r['change'])
    assert change in (-1,1)
    if change>0:a,b=b,a
    k=int(r['after'])+1
    assert a[:k-1]==b[:k-1] and a[k-1]!=b[k-1] and deck[a[k-1]][3]==deck[b[k-1]][3]
    test=Repair(deck,a,b)
    method='swap'
    path=test.swap(k)
    assert bool(path)==bool(int(r['old_to_new' if change<0 else 'new_to_old']))
    nodes=0
    join=max((m for m in range(k,len(b)) if test.direct(m)),default=0)
    if not path:
        for width,limit in [(1,512),(2,2048),(4,8192),(8,32768),(16,65536)]:
            path,n=test.connect(k,width,limit)
            nodes+=n
            if path:
                method=f'window{width}'
                break
        else:method='unknown'
    if path:
        (paths/f'{i}.witness').write_text(''.join(f'{x}\n'for x in path))
        assert path[:k]==b[:k]
    assert not join or test.connect(join,1,512)[0]
    return dict(case=i,group=r['group'],change=change,first=k,method=method,nodes=nodes,
                last_plain_splice=join,certified_to=max(join,k if path else 0),lost_steps=len(b))


def run(d,output,exe):
    meta=json.loads((d/'report.json').read_text())
    _,settings,new=readset(meta['arm'])
    assert sha(d/'pairs.csv')==meta['pairs'] and meta['new']==settings['results']
    config={k:str(v)for k,v in settings['parameters'].items() if k.startswith('STUDY_')}
    data=BASE/settings['dataset']
    manifest=indexed(data/'manifest.csv')
    table=indexed(d/'pairs.csv')
    ids=sorted(i for i,r in table.items()if int(r['change']))
    assert all(sha(data/f'{i}.txt')==manifest[i]['sha256'] for i in ids)
    output.mkdir(parents=True,exist_ok=False)
    todo=output/'list.ids'
    todo.write_text(''.join(f'{i}\n' for i in ids))
    local=output/'routes'
    env={k:v for k,v in os.environ.items() if not k.startswith('STUDY_')}
    subprocess.run([exe,data,todo,output/'checked.csv','1',local],env={**env,**config},check=True)
    result=[]
    rerun=indexed(output/'checked.csv')
    assert set(rerun)==set(ids)
    for i in ids:
        assert all(table[i][k]==v for k,v in rerun[i].items())
        deck=[tuple(map(int,line.split()))for line in (data/f'{i}.txt').read_text().splitlines()]
        result.append(trial(table[i],local,deck))
    write(output/'repairs.csv',result)
    summary={}
    for t,sign in [('gain',1),('loss',-1)]:
        a=[r for r in result if r['change']==sign]
        summary[t]=dict(count=len(a),methods=collections.Counter(r['method']for r in a),
                   live=sum(r['certified_to']>0 for r in a),
                   ten_more=sum(r['certified_to']>=r['first']+10 for r in a))
    print(meta['arm'],summary,flush=True)
    record=dict(replay=sha(exe),script=sha(__file__),pairs=meta['pairs'],
                repairs=sha(output/'repairs.csv'),totals=summary)
    (output/'certificates.json').write_text(json.dumps(record,sort_keys=True,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    p.add_argument('audit',type=Path,nargs='+')
    p.add_argument('--exe',type=Path,default=BASE/'exchange-retrace.exe')
    a=p.parse_args()
    if not __debug__:raise RuntimeError('Run without -O')
    for root in a.audit:run(root,a.output/root.name,a.exe)
