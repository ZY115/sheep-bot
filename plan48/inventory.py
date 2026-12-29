"""One-game, public-observation item planner. No I/O, simulator or hidden state.

Plan what becomes playable *after* a resource transition. Routes through
recognized dim cards are conditional on their observed geometry, so commit
only one tap and always check the real board again.
"""
from collections import Counter
from dataclasses import replace
from math import comb

import lifeline
import solver
from world import overlap

MOVE, UNDO, SHUFFLE, REVIVE = "移出", "撤回", "洗牌", "复活"


def _pad(values, n):
    return (list(values) + [0]*n)[:n]


def after_undo(s):
    if not 0 <= s.last < len(s.past) or not 0 <= s.last_kind < s.kinds or s.last_kind not in s.bar:
        return None
    x,y,_,k = s.past[s.last]
    if x >= 1000 or k not in (-1,s.last_kind):
        return None
    bar = list(s.bar)
    del bar[len(bar)-1-bar[::-1].index(s.last_kind)]
    tiles = [replace(t,lit=False) if t.lit and overlap((x,y),(t.x,t.y)) else t for t in s.tiles]
    tiles.append(solver.Tile(x,y,1+max((t.z for t in tiles),default=1000),s.last_kind))
    return replace(s,bar=bar,tiles=tiles,past=s.past[:s.last]+s.past[s.last+1:],
                   last=-1,last_kind=-1,held=len(tiles)-1,mind=[])


def move_left(s, *, revive=False):
    # Revival may bury the existing reserve. Count only the new upper row.
    out = [0]*s.kinds if revive else _pad(s.out,s.kinds)
    tiles = [t for t in s.tiles if not revive or t.x < 1000]
    for k in s.bar[:3]:
        out[k] += 1
    return replace(s,bar=s.bar[3:],tiles=tiles,out=out,held=-1,last=-1,last_kind=-1,mind=[])


def project(s, path, *, seventh=False):
    """Apply an ordered physical prefix, without inventing a hidden reveal."""
    bar = list(s.bar)
    out = _pad(s.out,s.kinds)
    cleared = _pad(s.cleared,s.kinds)
    gone = set()
    blockers = {}
    for i,t in enumerate(s.tiles):
        if not t.lit:
            blockers[i] = {j for j,u in enumerate(s.tiles) if u.z>t.z and overlap((u.x,u.y),(t.x,t.y))}
    def open_now(i):
        return i not in gone and (s.tiles[i].lit or bool(blockers[i]) and blockers[i]<=gone)
    for n,i in enumerate(path):
        if i<0:
            k=-1-i
            if k>=len(out) or out[k]<=0:
                return None
            out[k]-=1
        else:
            if i>=len(s.tiles) or (not n and i==s.held) or not open_now(i):
                return None
            k=s.tiles[i].kind
            if k<0:
                return None
            gone.add(i)
        prev=len(bar)
        bar=solver.push(bar,k)
        if len(bar)>6 and not (seventh and len(bar)==7 and n+1==len(path)):
            return None
        if prev>len(bar):
            cleared[k]+=3
    tiles = [replace(t,lit=open_now(i)) for i,t in enumerate(s.tiles) if i not in gone]
    return replace(s,tiles=tiles,bar=bar,cleared=cleared,out=out,held=-1,last=-1,last_kind=-1,mind=[])


def chances(tray, aside, counts, draws):
    """Exact P(a triple in the open sample) for a specified multiset, 4–6 slots.

    On a miss each color represented twice must be absent. With two taps
    left, each singleton can appear at most once including reserve matches.
    Count those samples by coefficient extraction, without replacement.
    """
    if len(tray) not in (4,5,6) or not 0<=draws<=sum(counts):
        raise ValueError("invalid tray or sample")
    ways=[1]
    other=0
    for k,n in enumerate(counts):
        missing=3-tray.count(k)
        if missing>7-len(tray):
            other+=n
            continue
        allowed=missing-1-aside[k]
        if allowed<0:
            return 1.0
        if allowed:
            expanded=[0]*(len(ways)+min(allowed,n))
            for i,w in enumerate(ways):
                for j in range(min(allowed,n)+1):
                    expanded[i+j]+=w*comb(n,j)
            ways=expanded
    misses=sum(w*comb(other,draws-i) for i,w in enumerate(ways) if i<=draws)
    return 1-misses/comb(sum(counts),draws)


def shuffle_estimates(s):
    """Two explicit priors. Exact conditional math does not make the priors exact."""
    seen=Counter(t.kind for t in s.tiles if t.kind>=0 and t.x<1000)
    aside=_pad(s.out,s.kinds)
    outside=Counter(s.bar)
    for t in s.tiles:
        if t.x>=1000 and t.kind>=0:
            outside[t.kind]+=1
            if t.lit:
                aside[t.kind]+=1
    draws=sum(t.lit and t.x<1000 for t in s.tiles)
    cleared=_pad(s.cleared,s.kinds)
    def estimate(groups):
        population=[]
        for k in range(s.kinds):
            used=outside[k]+cleared[k]+(s.out[k] if k<len(s.out) else 0)
            total=max(3*groups,3*((used+seen[k]+2)//3))
            population.append(total-used)
        return chances(s.bar,aside,population,draws)
    return tuple(estimate(g) for g in (5,6))


def continuations(s):
    """Count the best known first and second triple, protecting future room."""
    options=lifeline.routes(s)
    if not options:
        return (0,0,0)
    # Compare one representative path per executable first action.
    best=(1,0,0)
    for p in dict.fromkeys(options.values()):
        q=project(s,p)
        if q is None:
            continue
        second=lifeline.routes(q)
        best=max(best,(1+bool(second),7-len(q.bar),len(second)))
    return best


def _can_probe(s,i):
    t=s.tiles[i]
    if t.x>=1000 or t.kind<0 or not t.lit or i==s.held:
        return False
    exposes=t.pile>0 or any(not u.lit and overlap((t.x,t.y),(u.x,u.y)) for u in s.tiles)
    return exposes and (s.bar.count(t.kind)==1 or len(set(s.bar))<len(s.bar))


def early(s, used, available):
    """Keep space for the first post-shuffle triple if both priors agree."""
    if (SHUFFLE not in available or not used or MOVE in available or len(s.bar) not in (4,5)
            or s.mixed or any(t.lit and t.kind<0 for t in s.tiles) or lifeline.routes(s)):
        return False
    if lifeline.after_undo(s,used):
        return True
    actions=[i for i,t in enumerate(s.tiles) if t.lit and i!=s.held]
    actions.extend(-1-k for k,n in enumerate(s.out) if n)
    if not actions:
        return False
    now=shuffle_estimates(s)
    # Preserve any known clear after the next pick. A pile or a blocked
    # card can yield extra information, so require a larger margin there.
    for i in actions:
        q=project(s,[i])
        if q is None or len(q.bar)!=len(s.bar)+1 or lifeline.routes(q):
            return False
        extra=.15 if i>=0 and _can_probe(s,i) else .025
        if min(a-b for a,b in zip(now,shuffle_estimates(q)))<=extra:
            return False
    return True


def _prefer(a, action, why):
    if a.line[:1]==[action]:
        return a,None
    if not any(o.tile==action for o in a.options):
        return a,None
    return replace(a,options=sorted(a.options,key=lambda o:o.tile!=action),line=[action]),why


def chain(s,a):
    """Avoid a dead end after the first clear if we can see a second clear.

    Group equivalent prefixes by consumed tiles. A longer first prefix is
    acceptable only when both triples leave at least two free slots.
    """
    if (not a.options or not a.line or not 3<=len(s.bar)<=5
            or a.options[0].route_moves>=0 or a.options[0].win>=.999):
        return a,None
    routes=lifeline.routes(s)
    old=a.line[0]
    if old not in routes or len(routes)<2:
        return a,None
    def score(path):
        q=project(s,path)
        if q is None:
            return (0,0)
        paths=lifeline.routes(q)
        if not paths:
            return (0,0)
        return (10-len(q.bar)-min(map(len,paths.values())), len(paths))
    known={tuple(sorted(routes[old])):score(routes[old])}
    if next(iter(known.values()))[0]:
        return a,None
    ranked={}
    for o in a.options:
        if o.tile in routes:
            path=routes[o.tile]
            key=tuple(sorted(path))
            if key not in known:
                known[key]=score(path)
            ranked[o.tile]=known[key]
    if ranked:
        best=max(ranked,key=ranked.get)
        if ranked[best][0]>=2:
            return _prefer(a,best,"second_clear")
    return a,None


def prepare(s, a, available):
    """At five, compare setting up the reserve before consuming the sixth slot."""
    if (len(s.bar)!=5 or not a.options or not a.line or a.options[0].route_moves>=0 or a.options[0].win>=.999
            or lifeline.routes(s) or not {MOVE,SHUFFLE}&available):
        return a,None
    ranked, after = {}, {}
    for o in a.options:
        i=o.tile
        if (not 0 <= i < len(s.tiles) or i==s.held or not s.tiles[i].lit
                or s.tiles[i].x>=1000 or s.tiles[i].kind<0):
            continue
        q=project(s,[i])
        if q is None or len(q.bar)!=6:
            continue
        if MOVE in available:
            ranked[i]=continuations(move_left(q))[0]
        else:
            ranked[i]=len(q.bar)-len(set(q.bar))
            after[i]=q
    old=a.line[0]
    if old not in ranked or _can_probe(s,old):
        return a,None
    best=max(ranked,key=ranked.get)
    # A tie in pair count used to select the first numbered face, even
    # when another pair had substantially more remaining copies under
    # both population models. Keep any protected probe, route or tie on
    # which the two assumptions disagree. No hidden refill is assumed.
    if MOVE not in available and not s.mixed:
        tied = [i for i in ranked if ranked[i]==ranked[best]]
        if old in tied:
            best=old
        if len(tied)>1 and not _can_probe(s,best):
            estimates={i:shuffle_estimates(after[i]) for i in tied}
            for i in tied:
                if all(all(x>=y for x,y in zip(estimates[i],estimates[j])) for j in tied):
                    if all(x>y for x,y in zip(estimates[i],estimates[best])):
                        best=i
                    break
        if best!=old and ranked[best]>=ranked[old]:
            return _prefer(a,best,"setup_shuffle")
    if ranked[best]>ranked[old]:
        return _prefer(a,best,"setup_move" if MOVE in available else "setup_shuffle")
    return a,None


def arrange(s, a, used, available):
    """Apply to the common solver answer, after lifeline.protect()."""
    if (not a.options or not a.line or a.options[0].route_moves>=0 or a.options[0].win>=.999
            or len(s.bar) not in (3,4,5) or any(t.lit and t.kind<0 for t in s.tiles)):
        return a,None
    if early(s,used,available):
        return a,'early'
    if used:
        changed,why=chain(s,a)
        if why:
            return changed,why
    return prepare(s,a,available)


def recommend(s, a, available, *, used=()):
    """Choose among confirmed items only. Preserve original scores on uncertainty."""
    if len(s.bar)!=6 or a.options:
        return a,None
    if REVIVE in available:
        # No change in authority. The UI still checks exhaustion and face certainty.
        if available!={REVIVE} or not 0<=a.after<len(s.tiles) or s.tiles[a.after].x>=1000:
            return a,None
        ranked={}
        for i,t in enumerate(s.tiles):
            if not t.lit or t.x>=1000 or t.kind<0 or s.bar.count(t.kind)==2:
                continue
            q=project(s,[i],seventh=True)
            if q is not None:
                ranked[i]=continuations(move_left(q,revive=True))
        if a.after in ranked:
            best=max(ranked,key=ranked.get)
            if ranked[best][0]>ranked[a.after][0]:
                return replace(a,after=best),"revive_route"
        return a,None
    undo=after_undo(s) if UNDO in available and a.undo>=0 else None
    moved=move_left(s) if MOVE in available and a.move_out>=0 else None
    mix=SHUFFLE in available and a.shuffle>=0
    choices={MOVE:a.move_out,UNDO:a.undo,SHUFFLE:a.shuffle}
    def select(item, why):
        if item not in available or choices[item]<0:
            return a,None
        return replace(a,move_out=a.move_out if item==MOVE else -1,
                       undo=a.undo if item==UNDO else -1,shuffle=a.shuffle if item==SHUFFLE else -1),why
    if undo is not None:
        u=continuations(undo)
        if u[0] and (moved is None or u[0]>=continuations(moved)[0]):
            return select(UNDO,'undo_route')
    if moved is not None and continuations(moved)[0]:
        return select(MOVE,'move_route')
    if (moved is None and undo is not None and mix and not s.mixed
            and all(t.kind>=0 for t in s.tiles if t.lit)):
        before,after=shuffle_estimates(s),shuffle_estimates(undo)
        # Only credit a roomier shuffle if the next five-slot policy
        # will actually take it. A pile of an unrelated kind is not
        # evidence that spending the undo will rescue this pair.
        if (MOVE in used and min(y-x for x,y in zip(before,after))>0
                and early(undo,[*used,UNDO],{SHUFFLE})):
            return select(UNDO,'keep_room')
        if min(before)>0 and s.bar.count(s.last_kind)==2:
            return select(SHUFFLE, "keep_pair" if min(x-y for x,y in zip(before,after))>0
                          else "preserve_pair")
        if min(x-y for x,y in zip(before,after))>0 and not any(
                _can_probe(undo,i) for i in range(len(undo.tiles))):
            return select(SHUFFLE,'keep_pair')
    return a,None
