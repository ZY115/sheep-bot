"""Terminal proofs and the last reversible decision, without a hidden board."""
from control import M,U,S,R,Action,STOP,proof,forced,inv,six_distinct,free
import lifeline


def terminal(s,stock):
    if proof(s,stock):return True
    if not (len(s.bar)==6 and s.last>=0 and stock=={U} and forced(s)):return False
    q=inv.after_undo(s)
    if q is None or len(q.bar)!=5 or len(set(q.bar))!=5:return False
    # After undoing a jam, replaying the exact returned tile restores
    # this identical jam with the undo spent. No unseen outcome is possible
    # on that branch. Every different fifth-to-sixth play needs a match.
    return not matches(q)


def matches(s):
    picks=[i for i,t in enumerate(s.tiles) if i!=s.held and t.lit and t.kind in s.bar]
    picks.extend(-1-k for k,n in enumerate(s.out) if n and k in s.bar)
    return picks


def rating(s,i,order):
    # Priority is a directly visible clear, then a reveal on a real pile.
    # A recognized dim card is only a conditional route. Check it after a tap.
    q=inv.project(s,[i])
    route=bool(q and lifeline.routes(q))
    pile=i>=0 and s.tiles[i].pile>0
    return (route,pile,-order.get(i,len(order)+1),-i)


def amend(s,stock,a,chosen,level):
    if not level or s.fog or any(t<0 for t in s.bar) or any(t<0 for t in free(s)):return chosen,None
    if chosen.item is not None or not six_distinct(s,chosen.pick):return chosen,None
    # With neither M nor revival available, no tap or shuffle can save a
    # six-singleton tray. Undo may return to the same five-card state.
    undoable=U in stock and chosen.pick>=0 and s.tiles[chosen.pick].x<1000
    if level<2 and (undoable or M in stock or R in stock):return chosen,None
    if level<3 and (M in stock or R in stock):return chosen,None
    options=matches(s)
    if options:
        order={x.tile:j for j,x in enumerate(a.options)}
        return Action(None,max(options,key=lambda i:rating(s,i,order))),'pair'
    if M in stock:return Action(M),'move'
    if S in stock:return Action(S),'mix'
    if U in stock and s.last>=0:return Action(U),'back'
    if R in stock:return chosen,None
    if s.held<0 and (forced(s) or proof(s,stock)):return Action(STOP),'stop'
    return chosen,None
