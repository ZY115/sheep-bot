"""Explicit comparison of a greedy third copy and a delayed clear."""
import ctypes as c
import json
from collections import namedtuple
from foundation import WORK,BITS,public,sha
from control import Action
from predict import visible_subset
from visibility import repair


Entry=namedtuple('Entry','tap groups slots length ways capped direct opens')


class Alternative:
    def __init__(self,cfg):
        name=cfg.deeper
        assert name.isalnum()
        path=WORK/(name+'.dll')
        assert sha(path)==json.loads(path.with_suffix('.json').read_text())['program']
        self.lib=c.CDLL(str(path))
        self.lib.longer.argtypes=[c.POINTER(c.c_short),*([c.c_int]*4),c.POINTER(c.c_int),c.c_int]
        self.result=(c.c_int*(8*64))()

    def inspect(self,cfg,s,stock,first):
        if len(s.bar)<2 or len(s.bar)>5 or s.held>=0:return []
        t=s.tiles[first].kind if first>=0 else -1-first
        if t<0 or s.bar.count(t)!=2 or not any(v.kind==t and not v.lit for v in s.tiles):return []
        q=visible_subset(repair(s,area=1))
        if q is None or len(q.tiles)>56 or q.kinds>24:return []
        x=public(q,sum(BITS[k] for k in stock))
        packet=(c.c_short*len(x)).from_buffer(x)
        n=self.lib.longer(packet,len(packet),first,cfg.groups,cfg.budget,self.result,64)
        if n<0:raise ValueError('bad longer continuation')
        return [Entry(*self.result[i:i+8]) for i in range(0,8*n,8)]

    def choose(self,cfg,s,stock,a,base,decision,log):
        if base.item is not None or decision!=base or not a.options or a.options[0].route_moves>=0:return decision
        choices=self.inspect(cfg,s,stock,base.pick)
        if not choices:return decision
        log['checked']+=1
        prior=choices[0]
        order={x.tile:i for i,x in enumerate(a.options)}
        candidates=[x for x in choices[1:] if x.groups>=prior.groups+cfg.extra and
                    (x.direct or not cfg.direct) and (not cfg.strict_depth or not x.capped)]
        if not candidates:return decision
        def score(x):
            return x.groups,x.slots,x.direct,x.opens,-order.get(x.tap,len(order)),-x.tap
        high=max(candidates,key=score)
        log['advantage']+=high.groups-prior.groups
        log['later']+=1
        if cfg.defer_shadow:return decision
        return Action(None,high.tap)


def options(p):
    p.add_argument('--deeper',default='')
    p.add_argument('--groups',type=int,default=6)
    p.add_argument('--budget',type=int,default=1536)
    p.add_argument('--extra',type=int,default=2)
    p.add_argument('--direct',action='store_true')
    p.add_argument('--strict-depth',action='store_true')
    p.add_argument('--defer-shadow',action='store_true')
