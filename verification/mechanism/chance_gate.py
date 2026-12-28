"""Optional analytic next-group comparison. Never receives a board or unrevealed face."""
from collections import Counter
from risk import Chance,position
from control import Action,STOP,U,M,S,R

REGIMES = dict(flat=['uniform'],nominal=['quota18'],low=['quota15'],
               robust=['uniform','quota15','quota18'],stress=['uniform','quota15','quota18','avoid','repeat'])


class Gate:
    def __init__(self,cfg,inner):
        self.inner=inner
        self.model=Chance(cfg.chance_binary)
        self.stats=Counter()

    def choose(self,cfg,s,stock,used,steps,a,base,log):
        chosen=self.inner.choose(cfg,s,stock,used,steps,a,base,log)
        if not cfg.chance or chosen.item==STOP or not cfg.begin_hand<=len(s.bar)<=5:return chosen
        if chosen.item and (chosen.item not in (M,S,U) or cfg.defer_item>1):return chosen
        if not any(t.lit and t.pile>0 for t in s.tiles):return chosen
        if cfg.after_move and M in stock:return chosen
        if cfg.before_wash and s.mixed:return chosen
        view=position(s)
        if view is None:return chosen
        if a.options and a.options[0].route_moves>=0:return chosen
        selected=chosen.pick if not chosen.item else None
        plans=[]
        for regime in REGIMES[cfg.chance]:
            status,p,n=self.model.rates(view,regime,selected)
            if status!='blind' or not p or (selected is not None and selected not in p):return chosen
            plans.append(p)
            self.stats['nodes']+=n
        self.stats['blind']+=1
        piles=[i for i,t in enumerate(s.tiles) if t.lit and t.pile>0 and all(i in p for p in plans)]
        def scores(i):
            gains=[p[i]-(p[selected] if selected is not None else cfg.defer_item) for p in plans]
            return min(gains),sum(gains)/len(gains)
        if not piles:return chosen
        # Break equalities with the old policy ranking to preserve its longer-horizon signal.
        rank={u.tile:j for j,u in enumerate(a.options)}
        best=max(piles,key=lambda i:(*scores(i),-rank.get(i,i+1000)))
        floor,average=scores(best)
        if average>0:self.stats['advantage']+=1
        if floor<=cfg.min_gain+1e-9 or average<=cfg.avg_gain+1e-9:return chosen
        if cfg.require_undo and U not in stock:return chosen
        self.stats['changed']+=1
        self.stats['items']+=int(bool(chosen.item))
        self.stats['gain_bp']+=round(10000*average)
        if cfg.chance_shadow:return chosen
        log['once']=1
        return Action(None,best)
