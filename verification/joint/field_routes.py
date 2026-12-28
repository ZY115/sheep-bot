"""Retrospective checks on incomplete field logs. Never feed later reveals to a live policy."""
from dataclasses import replace
from functools import lru_cache

from joint_data import paired  # sets up repository imports
import field
import solver
from plan48.inventory import project
from world import overlap


def state(e):
    a=e['situation']
    return solver.Situation(**{**a,'tiles':[solver.Tile(**t) for t in a['tiles']]})


def same(a,b):
    return (a.x,a.y,a.kind)==(b.x,b.y,b.kind)


def overlaps(a,b):
    return overlap((a.x,a.y),(b.x,b.y))


def stop(game,events):
    end=next(e for e in reversed(events) if e['event']=='end')
    assert not any(e['layout']['complete'] for e in events if e['event']=='end')
    p=next(e for e in reversed(events) if e['event']=='plan')
    s=state(p)
    if game==1:
        sent=next(e for e in reversed(events) if e['event']=='sent')
        assert end['result']=='blocked' and len(end['pending'])==1 and end['step']==sent['step']==35
        assert sent['face']==end['pending'][0][0] and sent['face']['sure']
        assert end['bar'].count(sent['face']['kind'])==2
        assert len(solver.push(end['bar'],sent['face']['kind']))==3
        print(game,'pending tap would clear a triple if accepted')
        return
    assert end['bar']==s.bar and len(s.bar)==6 and not p['answer']['line']
    available=[t.kind for t in s.tiles if t.lit]+[k for k,n in enumerate(s.out) for _ in range(n)]
    assert min(available)>=0 and not any(len(solver.push(s.bar,k))<=6 for k in available)
    assert len(set(s.bar))==5
    if game==3:
        assert end['result']=='stopped' and set(end['used'])=={'移出','撤回'}
        assert any(e['event']=='rescue' and e['action']=='try' and e['item']=='洗牌' for e in events)
        assert not any(e['event']=='rescue' and e['action']=='applied' and e['item']=='洗牌' for e in events)
    else:
        assert end['result']=='lost' and set(end['used'])=={'撤回','移出','洗牌','复活'}
    print(game,end['step'],end['result'],len(available),'recognized taps, none clears,',
          len(end['used']),'resources consumed')


def interval(events,first,last):
    i=next(i for i,e in enumerate(events) if e['event']=='plan' and e['step']==first)
    j=next(j for j,e in enumerate(events) if j>i and e['event']=='plan' and e['step']==last)
    window=events[i:j+1]
    assert not any(e['event']=='rescue' and e['action']=='applied' for e in window)
    accepted=[e for e in window if e['event']=='accepted']
    assert [e['step'] for e in accepted]==list(range(first+1,last+1))
    s=state(window[0])
    bar=s.bar
    for e in accepted:
        assert e['face']['sure']
        bar=solver.push(bar,e['face']['kind'])
        assert bar==e['bar'] and len(bar)<=6
    assert bar==state(window[-1]).bar
    actual=(len(s.bar)+len(accepted)-len(bar))//3
    assert sum(state(window[-1]).cleared)-sum(s.cleared)==3*actual
    return window,s,actual


def piles(game,events,start,stop_at,links,alternative):
    # Keep only initially lit cards and reserve. Each added card is an actual
    # later lit pile top. The only way to reach it is to take its predecessor.
    window,s,actual=interval(events,start,stop_at)
    assert s.held<0 and not s.mixed
    tiles=[t for t in s.tiles if t.lit]
    assert tiles==s.tiles[:len(tiles)] and all(t.x<1000 for t in tiles)
    root_len=len(tiles)
    for previous,tap_step,seen_step in links:
        above=tiles[previous]
        assert above.pile>0
        j=next(j for j,e in enumerate(window) if e['event']=='accepted' and e['step']==tap_step)
        taken=window[j]
        p=next(e for e in reversed(window[:j]) if e['event']=='plan')
        at=p['answer']['line'][tap_step-p['step']-1]
        assert at>=0 and not taken['loose'] and taken['face']['kind']==above.kind
        assert same(above,state(p).tiles[at])
        after=next(e for e in window[j+1:] if e['event']=='plan' and e['step']==seen_step
                   and any(t.lit and t.x==above.x and t.y==above.y-1 for t in state(e).tiles))
        below,=[t for t in state(after).tiles if t.lit and t.x==above.x and t.y==above.y-1]
        assert below.kind>=0 and overlaps(above,below)
        assert all(not overlaps(t,below) or t.x==above.x and t.pile>0 for t in tiles)
        tiles.append(replace(below,z=above.z-1,lit=False))
    # No other revealed cards or inferred dim labels are used in this replay.
    q=replace(s,tiles=tiles)
    assert len({i for i in alternative if i>=0})==sum(i>=0 for i in alternative)
    assert all(i in alternative for i in range(root_len,len(tiles)))
    final=project(q,alternative)
    assert final is not None and sum(final.cleared)-sum(s.cleared)==3*(actual+1)
    assert len(final.bar)<6 and len(alternative)<=stop_at-start+1
    print(game,'steps',start,stop_at,'observed vs retrospective triples',actual,actual+1,
          'retrospective taps',len(alternative),'final slots',len(final.bar),'later reveals',len(links))


def maximum(s,allow):
    """Exhaust all legal no-item orders on a static observation; ignore future reveals."""
    assert s.held<0
    vals=[t.kind for t in s.tiles]+[k for k,n in enumerate(s.out) for _ in range(n)]
    never=1<<len(vals)
    need=[0]*len(vals)
    for i,t in enumerate(s.tiles):
        if t.kind<0 or not allow(t):
            need[i]=never
        elif not t.lit:
            need[i]=sum(1<<j for j,u in enumerate(s.tiles) if u.z>t.z and overlaps(t,u)) or never
    @lru_cache(None)
    def search(taken,bar):
        best=0
        for i,k in enumerate(vals):
            if (taken>>i)&1 or need[i]&~taken:continue
            nxt=tuple(sorted(solver.push(list(bar),k)))
            if len(nxt)>6:continue
            best=max(best,int(len(nxt)<len(bar))+search(taken|(1<<i),nxt))
        return best
    values={}
    for i,k in enumerate(vals):
        if need[i]:continue
        b=solver.push(s.bar,k)
        if len(b)<=6:values[i]=int(len(b)<len(s.bar))+search(1<<i,tuple(sorted(b)))
    return values


def third(events):
    # The restart has its own kind numbering and step counter.
    i=next(i for i,e in enumerate(events) if e['event']=='rescue' and e['action']=='applied' and e['item']=='移出')
    window,s,actual=interval(events[i+1:],8,15)
    first=window[0]['answer']['line'][0]
    assert actual==2 and first==10
    candidate=[2,13,4,8,16,12,17,0,5,14]
    end=project(s,candidate)
    assert end is not None and sum(end.cleared)-sum(s.cleared)==12
    scores=maximum(s,lambda t:True)
    assert scores[first]==2 and scores[candidate[0]]==max(scores.values())==4
    shown=[t for e in window[1:] if e['event']=='plan' for t in state(e).tiles if t.lit]
    def seen(t):
        return t.lit or any(same(t,u) for u in shown)
    reduced=maximum(s,seen)
    print(3,'restart 8, actual',actual,'known static maxima by actual and alternative first tap',
          scores[first],scores[candidate[0]],'unconfirmed dim taps',sum(not seen(s.tiles[j]) for j in candidate),
          'restricted best',max(reduced.values()))


def main():
    assert __debug__
    games=field.load()
    for g,es in games.items():stop(g,es)
    piles(2,games[2],147,150,[(0,150,150)],[0,10,3,7])
    third(games[3])
    piles(4,games[4],117,129,[(3,121,121),(14,124,124),(15,128,128),(0,122,124)],
          [3,0,11,14,6,15,16,10,-11,17,-13,-13])


if __name__=='__main__':
    main()
