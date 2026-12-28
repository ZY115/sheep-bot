"""The carry comparator and the public per-decision boundary. No judge import."""
from collections import Counter
from dataclasses import replace
from typing import NamedTuple

from plan48 import inventory as inv
from plan48.terminal import pointless
import solver
import lifeline
from visibility import repair
from bridge import rank as carry

M,U,S,R=inv.MOVE,inv.UNDO,inv.SHUFFLE,inv.REVIVE
CODES={M:'M',U:'U',S:'S',R:'R',None:'P'}
STOP='stop'
CODES[STOP]='X'


class Action(NamedTuple):
    item:str|None=None
    pick:int|None=None


def rescore(s,raw,used,available):
    raw,_=inv.recommend(s,raw,available)
    value={U:raw.undo,M:raw.move_out,S:raw.shuffle}
    def score(k):
        return (-value[k]*(.7 if k==M and M in used else 1),M in used and k==M)
    item=min((k for k in value if value[k]>=0),key=score,default=None)
    if R not in available:
        return Action(item) if item else Action(STOP)
    pick=raw.after
    if -len(s.out)<=pick<0 and s.out[-pick-1]:
        board=[j for j,t in enumerate(s.tiles) if t.lit and t.x<1000]
        def support(j):
            bar=solver.push(s.bar,s.tiles[j].kind)
            free=bar[:3]+[s.tiles[k].kind for k in board if j!=k]
            bar=bar[3:]
            pairs={k for k in bar if bar.count(k)==2}
            return (len(pairs&set(free)),len(pairs),len(set(bar)&set(free)))
        pick=max(board,key=support,default=99999)
    return Action(R,pick) if 0<=pick<len(s.tiles) and s.tiles[pick].x<1000 else Action(STOP)


def jammed(s):
    if len(s.bar)!=6:return False
    return not any(t.lit and s.bar.count(t.kind)==2 for t in s.tiles) and not any(
            n and s.bar.count(k)==2 for k,n in enumerate(s.out))


def proposal(s,stock,used,steps,child,mixed=False,shelf=False,undo_flow=False):
    args=dict(seconds=0,rollouts=240,threads=1,most=12,seed=steps+1,session=child)
    switch=mixed and s.mixed and s.held<0 and not jammed(s) and all(t.x<1000 for t in s.tiles)
    v=repair(s,area=1)
    a=None
    if (shelf and any(t.x>=1000 for t in s.tiles) or undo_flow and s.held>=0) and not jammed(s):
        from shelf import rank
        a=rank(v,**args)
    projected=a is not None
    if not projected:
        a=carry(replace(v,mixed=False,mind=[]) if switch else v,**args)
    if switch:a.mind=[]
    if not projected and used and (s.held>=0 or s.mixed and not switch):
        a,_=lifeline.protect(s,a)
    available=stock-{R}
    if s.last<0:available.discard(U)
    a,why=inv.arrange(s,a,used,available)
    if a.options:
        assert a.line
        return a,Action(S) if why=='early' else Action(None,a.line[0])
    assert jammed(s)
    if not available and R in stock:available={R}
    if not available or pointless(s,used,available,allow_revive=R in stock or R in used):
        return a,Action(STOP)
    t=replace(s,moves=int(bool(available&{R,M})),undos=int(U in available),shuffles=int(S in available))
    raw=solver.decide(t,**args)
    assert not raw.options
    return a,rescore(s,raw,used,available)


def free(s):
    return [t.kind for t in s.tiles if t.lit]+[k for k,n in enumerate(s.out) if n]


def forced(s):
    """The next ordinary tap cannot reach any triple before the tray fills.
    Requires a complete list of present bright cards. No assumption on hidden faces."""
    if len(s.bar)<5 or s.fog or any(k<0 for k in s.bar):return False
    avail=free(s)
    if not avail or min(avail)<0:return False
    if len(s.bar)==6:return all(s.bar.count(k)<2 for k in avail)
    # With five distinct tiles at least the penultimate pick must make a pair.
    return len(set(s.bar))==5 and set(s.bar).isdisjoint(avail)


def proof(s,stock):
    """Only prove a terminal loss when even optimistic resource use cannot help."""
    if not forced(s) or {M,R}&stock:return False
    if len(s.bar)==5:
        if S in stock:return False
        if U not in stock:return True
        # Undoing a fresh tap can reveal no extra *bright* faces after restoring it.
        # Undoing the previous one now may still change which 5th tap is available.
        return s.last<0
    if U in stock and s.last>=0:
        if S in stock:return False
        q=inv.after_undo(s)
        return q is not None and forced(q)
    return S not in stock or len(set(s.bar))==6


def bare(s,child,steps):
    assert not any((s.moves,s.shuffles,s.undos)) and not any(s.out)
    a=solver.decide(repair(s,area=1),seconds=0,rollouts=240,threads=1,most=12,seed=steps+1,session=child)
    if a.options:
        assert a.line
        return a,Action(None,a.line[0])
    assert jammed(s)
    return a,Action(STOP)


def advance_m(s,stock,a,base,limit):
    if M in stock and a.options and limit<=len(s.bar)<6 and not lifeline.routes(s):
        return Action(M)
    return base


def choose(cfg,s,stock,used,steps,a,base,log):
    if cfg.mode in ('carry','bare'):return base
    if cfg.mode=='stop':
        return Action(STOP) if proof(s,stock) else base
    if cfg.mode=='mixed':return base
    if cfg.mode.startswith('move'):
        if M in stock and a.options and 3<=len(s.bar)<6 and not lifeline.routes(s):
            if len(s.bar)>=int(cfg.mode[4:]):return Action(M)
        return base
    if cfg.mode.startswith('wash'):
        if M not in stock and S in stock and a.options and int(cfg.mode[4:])<=len(s.bar)<6 and not lifeline.routes(s):
            return Action(S)
        return base
    raise KeyError(cfg.mode)


def timing(cfg,s,stock,a,chosen,log):
    if not cfg.priority or S not in stock or M in stock or chosen.item in (S,R,STOP):return chosen
    n=len(s.bar)
    if n<cfg.priority or s.fog:return chosen
    if n==6:
        if chosen.item!=U or not jammed(s):return chosen
        if cfg.close and len(set(s.bar))==6:return chosen
    else:
        if not a.options or lifeline.routes(s) or a.options[0].route_moves>=0:return chosen
        if cfg.close and U not in stock:return chosen
        if cfg.close==2 and len(set(s.bar))==n:return chosen
    log['timing']+=1
    return Action(S)


def six_distinct(s,tile):
    if len(s.bar)!=5 or len(set(s.bar))!=5:return False
    k=s.tiles[tile].kind if tile>=0 else -1-tile
    return k>=0 and k not in s.bar


def safe_prefix(s,line):
    """Cut before the first avoidable sixth singleton, using no unseen card.

    A known batch that clears at slot six or seven is kept intact. The first
    tap was evaluated separately by the full player. Reobserve before a
    subsequent tap would leave no pair, whatever lies beneath it.
    """
    if len(line)<2:return line
    bar=list(s.bar)
    for j,tile in enumerate(line):
        if tile>=len(s.tiles):return line[:max(1,j)]
        k=s.tiles[tile].kind if tile>=0 else -1-tile
        if k<0:return line[:max(1,j)]
        if j and len(bar)==5 and len(set(bar))==5 and k not in bar:return line[:j]
        bar=solver.push(bar,k)
    return line
