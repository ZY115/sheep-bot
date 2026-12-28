"""Independent tests for irreversible sixth singletons and immediate undo loops."""
import foundation
from itertools import combinations_with_replacement
from control import solver,M,U,S,R,STOP,Action,forced,proof,six_distinct
from shield import amend,terminal


def check():
    stops=extra=examined=0
    for n in (5,6):
        for cards in combinations_with_replacement(range(7),n):
            if any(cards.count(k)>2 for k in cards):continue
            if any(cards.count(k)<cards.count(k+1) for k in range(6)):continue
            for avail in range(1,128):
                active=[k for k in range(7) if avail>>k&1]
                for k in [-1,*sorted(set(cards))]:
                    # The returned tile either covers the first free one or
                    # sits apart. Its replay restores exactly the current jam.
                    for cover in [0,1]:
                        loc=16*active[0] if cover else 160
                        s=solver.Situation([solver.Tile(16*t,0,1000,t) for t in active],
                            list(cards),7,[0]*7,[0]*7,hidden=-1,last=0 if k>=0 else -1,
                            last_kind=k,past=[] if k<0 else [(loc,0,2000,k)])
                        if n==6:
                            if k<0 or not terminal(s,{U}):continue
                            stops+=1;extra+=not proof(s,{U})
                            assert not any(cards.count(t)>=2 for t in active)
                            restored=list(cards);restored.remove(k)
                            # With a different selection, arbitrarily favorable
                            # hidden outcomes still cannot supply a seventh hit.
                            for t in active[cover:]:
                                trial=restored+[t]
                                assert len(trial)==6 and len(set(trial))==6
                            assert not terminal(s,{M,U}) and not terminal(s,{R,U})
                        elif len(set(cards))==5:
                            for i,t in enumerate(active):
                                if t in cards:continue
                                for stock in [set(),{S},{U},{U,S},{M}]:
                                    a=solver.Answer([])
                                    q,why=amend(s,stock,a,Action(None,i),3)
                                    assert q.item==STOP or (q.item in stock and (q.item!=U or k>=0)) or (
                                        q.item is None and not six_distinct(s,q.pick))
                                    examined+=1
    assert extra>0
    print(stops,'stops with last undo,',extra,'additional certificates,',examined,'dangerous moves intercepted')


if __name__=='__main__':check()
