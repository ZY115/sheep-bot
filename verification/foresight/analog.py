"""Belief rollouts and a paired scorer. No access to synthetic board objects."""
import ctypes as c
import json
from foundation import WORK,sha,public,BITS
from control import Action,M,U,S,R,STOP,proof,forced
from predict import T,D,load_path,visible_subset,key,action,ITEM
from strategy import proposal_order,depth,plain
from visibility import repair
from conditions import allowed


class Voters:
    def __init__(self,library,weights,samples=6):
        path=WORK/(library+'.dll')
        assert library.isalnum() and 0<=samples<=128
        assert sha(path)==json.loads(path.with_suffix('.json').read_text())['program']
        self.lib=c.CDLL(str(path))
        self.lib.append.argtypes=[D,c.c_int,c.c_int]
        self.lib.compare.argtypes=[c.POINTER(c.c_short),c.c_int,c.POINTER(c.c_int),
                                   c.c_int,c.c_int,c.c_int,c.c_int,D,c.c_int]
        self.lib.paired_scores.argtypes=[D,D,c.c_int,D]
        self.output=(T*(80*96))()
        self.samples=samples
        for i,name in enumerate(weights.split('+')):
            loc=load_path(name)
            fit=json.loads((loc.parent/'fit.json').read_text())
            assert sha(loc)==fit['weights'] and fit['layout']==[480,160,80,240,96,48,8]
            assert fit['args']['flat']==(samples==0)
            a=loc.read_bytes();w=(T*(len(a)//4)).from_buffer_copy(a)
            if self.lib.append(w,len(w),int(i==0))!=i+1:raise ValueError('bad comparison model')

    def estimate(self,s,stock,order,first,protect):
        q=visible_subset(s)
        if q is None or len(q.tiles)>56 or q.kinds>24 or len(q.bar)>6:return {}
        raw=public(q,sum(BITS[k] for k in stock))
        packet=(c.c_short*len(raw)).from_buffer(raw)
        codes=(c.c_int*max(1,len(order)))(*order)
        n=self.lib.compare(packet,len(packet),codes,len(order),first,protect,self.samples,self.output,96)
        if n<0:raise ValueError('invalid public packet or inconsistent branch')
        return {int(self.output[i]):self.output[i:i+80] for i in range(0,80*n,80)}


def gain(r,cfg):
    # Several trained replicas can agree on sign or disagree on a high-variance deviation.
    return r[40]-cfg.risk*r[41]-cfg.damage*r[32]


def horizon(r):
    u=r[44:]
    return (.12*u[4]+.07*u[5]+.03*u[6]-.04*u[7]+.12*u[11]-.23*u[20]+.015*u[31])


def options(p):
    p.add_argument('--worlds',type=int,default=6)
    p.add_argument('--risk',type=float,default=.3)
    p.add_argument('--damage',type=float,default=.0)
    p.add_argument('--horizon',type=float,default=.0)
    p.add_argument('--screen',type=int,default=3)
    p.add_argument('--relax',type=int,default=0)
    p.add_argument('--stage',type=int,default=40)
    p.add_argument('--first-m',type=int,default=0)
    p.add_argument('--keep',action='store_true')
    p.add_argument('--preserve',action='store_true')


class Player:
    def __init__(self,cfg):
        self.voters=Voters(cfg.library,cfg.weights,cfg.worlds)

    def decide(self,cfg,s,stock,used,steps,a,base,log):
        n=len(s.bar)
        if base.item==STOP:return base
        if proof(s,stock) and cfg.mode!='mirror':return Action(STOP)
        if n<cfg.screen or s.kinds>24 or len(s.tiles)>56 or len(s.past)<cfg.stage:return base
        if a.options and a.options[0].route_moves>=0:return base
        if n==6 and a.options and len(a.options)<2:return base
        if n==6 and base.item in (M,U,S) and len(stock-{R})<2:return base
        original=key(base)
        estimated=self.voters.estimate(repair(s,area=1),stock,proposal_order(a,base),original,cfg.protect)
        if original not in estimated:return base
        log['roots']+=1;log['arms']+=len(estimated)
        log['joint']+=int(any(plain(i) for i in estimated) and any(not plain(i) for i in estimated))
        if cfg.mode=='mirror':return base
        r=estimated[original]
        visible=int(r[7])
        def score(j):
            if j==original:return 0.
            v=estimated[j]
            return gain(v,cfg)+cfg.horizon*(horizon(v)-horizon(r))
        default=original
        # A forced intervention on the next pick is avoidable at five when a
        # matching bright card is available. Otherwise shuffle before the sixth.
        safe=[j for j,v in estimated.items() if plain(j) and not v[22]]
        if base.item is None and r[22] and not stock&{M,U,R}:
            if safe:return action(max(safe,key=score))
            if S in stock:return Action(S)
        if getattr(cfg,'subset','all')!='all' and cfg.early<6:raise ValueError('ablate without fixed M fallback')
        if cfg.early<=n<6 and visible==0 and not r[9] and ITEM[M] in estimated:
            default=ITEM[M]
        if cfg.mode=='forecastbase':return action(default)
        best=default
        top=score(default)
        for k,v in estimated.items():
            if k==default or not allowed(getattr(cfg,"subset","all"),original,k):continue
            both=plain(k) and plain(default)
            if k>=1000:
                if not cfg.life:continue
                threshold=cfg.life_margin
            elif plain(k):
                if v[22] and not stock&{M,U,R}:continue
                if cfg.mode=='forecastitems' and k!=original:continue
                if depth(v)<min(3,visible)-cfg.relax:continue
                if cfg.keep and r[18] and not v[18] and depth(v)<=depth(r):continue
                threshold=cfg.margin if both else cfg.resource_margin
            else:
                if k==ITEM[M] and (n<cfg.move_min or visible>cfg.first_m):continue
                if k==ITEM[U] and (visible or n<cfg.undo_min):continue
                if k==ITEM[S] and (visible or n<cfg.wash_min or (cfg.preserve and M in stock)):continue
                threshold=cfg.resource_margin
                if k==ITEM[U]:threshold+=cfg.undo_cost
                if k==ITEM[S] and n<6:threshold+=cfg.wash_cost
            value=score(k)-threshold
            if value>top:top=value;best=k
        return action(best)

    def choose(self,cfg,s,stock,used,steps,a,base,log):
        result=self.decide(cfg,s,stock,used,steps,a,base,log)
        if result!=base:
            if result.item is None and result.pick>=0 and s.tiles[result.pick].pile>0:log['probe']+=1
            if result.item in (U,S,M) and len(s.bar)<6:log['early']+=1
            if result.item is None and base.item is None:
                def hit(i):return s.bar.count(s.tiles[i].kind if i>=0 else -1-i)==2
                if hit(base.pick) and not hit(result.pick):log['delay']+=1
        return result
