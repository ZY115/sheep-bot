"""Cross-check no-move certificates with an independent optimistic game.

Every pick may reveal one or more *arbitrary* kinds. Washing can offer every
kind at once. Undo returns the exact previous tray, and the most recent card
is immediately eligible again. These privileges can only help the player.
"""
from itertools import combinations_with_replacement,product
from functools import lru_cache
import foundation
from control import forced,proof,M,U,S,R,solver

ALL=tuple(range(7))


@lru_cache(None)
def saves(bar,available,can_undo,can_mix,previous):
    for t in available:
        if bar.count(t)>=2:return True
        if len(bar)==6:continue
        if saves(tuple(sorted(bar+(t,))),ALL,can_undo,can_mix,(bar,available)):
            return True
    if can_mix and saves(bar,ALL,can_undo,False,previous):return True
    if can_undo and previous:
        old,free=previous
        if saves(old,free,False,can_mix,None):return True
    return False


def test():
    trials=plain=terminal=0
    for n in [5,6]:
        for bar in combinations_with_replacement(ALL,n):
            # One representative for each pattern, including six singletons.
            if tuple(sorted(set(bar)))!=ALL[:len(set(bar))] or any(bar.count(t)>2 for t in bar):continue
            if any(bar.count(t)<bar.count(t+1) for t in ALL[:-1]):continue
            for mask in range(1,1<<len(ALL)):
                available=tuple(t for t in ALL if mask>>t&1)
                for last in [-1,*sorted(set(bar))]:
                    prev=None
                    if last>=0:
                        unbar=list(bar);unbar.remove(last)
                        prev=tuple(unbar),tuple(sorted(set(available+(last,))))
                    s=solver.Situation([solver.Tile(16*t,0,1000,t) for t in available],
                          list(bar),7,[0]*7,[0]*7,hidden=-1,last=0 if last>=0 else -1,
                          last_kind=last,past=[] if last<0 else [(112,0,2000,last)])
                    if forced(s):
                        plain+=1
                        assert not saves(bar,available,False,False,None)
                    for undo,mix in product([False,True],repeat=2):
                        stock=({S} if mix else set())|({U} if undo else set())
                        assert not proof(s,stock|{M}) and not proof(s,stock|{R})
                        trials+=1
                        if proof(s,stock):
                            terminal+=1
                            assert not saves(bar,available,undo,mix,prev),(bar,available,stock,prev)
                    s.fog=[(4,4)]
                    assert not proof(s,set())
                    s.fog=[]
                    s.tiles[0].kind=-1
                    assert not proof(s,set())
    print(trials,'inventory combinations,',plain,'no ordinary exit,',terminal,'certified stops')


if __name__=='__main__':test()
