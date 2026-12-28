"""Optional policy improvement layer; decisions use only current public information."""
from control import Action,M,U,S,R,STOP
from predict import key,action
from strategy import plain
from swift import Policy
import lifeline


def options(p):
    p.add_argument('--actor')
    p.add_argument('--actor-lib',default='swift2')
    p.add_argument('--phase',choices=['any','before','after','mixed','last','spent','afterlife','critical','resource'],default='any')
    p.add_argument('--since',type=int,default=0)
    p.add_argument('--bar',type=int,default=0)
    p.add_argument('--gap',type=float,default=0.)
    p.add_argument('--price',type=float,default=0.)
    p.add_argument('--prior',type=float,default=0.)
    p.add_argument('--gate',type=int,choices=[0,1,2,3],default=0)
    p.add_argument('--tap-only',action='store_true')
    p.add_argument('--conserve',action='store_true')
    p.add_argument('--single',action='store_true')


class Blend:
    def __init__(self,cfg,inner):
        self.inner=inner
        self.actor=Policy(cfg.actor_lib,cfg.actor)
        if hasattr(inner,'voters'):self.voters=inner.voters

    def choose(self,cfg,s,stock,used,steps,a,base,log):
        preferred=self.inner.choose(cfg,s,stock,used,steps,a,base,log)
        if preferred.item==STOP or len(s.past)<cfg.since or len(s.bar)<cfg.bar:return preferred
        if cfg.phase=='before' and M in used:return preferred
        if cfg.phase=='after' and M not in used:return preferred
        if cfg.phase=='mixed' and not s.mixed:return preferred
        if cfg.phase=='last' and (S in stock or M in stock):return preferred
        if cfg.phase=='spent' and stock:return preferred
        if cfg.phase=='afterlife' and R not in used:return preferred
        if cfg.phase=='critical' and len(s.bar)<4 and M not in used:return preferred
        if cfg.phase=='resource' and preferred.item is None and len(s.bar)<5:return preferred
        if cfg.gate and a.options and a.options[0].route_moves>=0:return preferred
        if cfg.gate>=2 and preferred.item is None:
            k=s.tiles[preferred.pick].kind if preferred.pick>=0 else -1-preferred.pick
            if s.bar.count(k)==2:return preferred
            if cfg.gate>=3 and lifeline.routes(s):return preferred
        codes,values=self.actor.estimate(s,stock)
        origin=key(preferred)
        if origin not in codes:return preferred
        log['policy_calls']+=1
        log['policy_actions']+=len(codes)
        log['policy_both']+=any(plain(k)for k in codes) and any(not plain(k)for k in codes)
        rank={u.tile:i for i,u in enumerate(a.options)}
        def score(k,v):
            if k==origin:return v
            if k>=1000:return v-cfg.gap
            if not plain(k) or not plain(origin):
                if cfg.tap_only or (cfg.conserve and M in stock and action(k).item in (S,U)):return -1.e10
                return v-cfg.price
            return v-cfg.gap-cfg.prior*min(rank.get(k,6),6)
        best=max(codes,key=lambda k:(score(k,codes[k]),k==origin))
        pick=action(best)
        if cfg.single and pick.item is None:log['once']=1
        if pick!=preferred:
            log['policy_changes']+=1
            if preferred.item or pick.item:log['policy_resources']+=1
            elif len(s.bar)>=4:log['policy_late']+=1
        return pick
