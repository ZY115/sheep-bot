"""Only the observed Situation, remaining inventory and incumbent action cross this boundary."""
import ctypes as C
import lifeline
from joint_data import WORK, BITS, public, sha

CODE={'移出':-101,'撤回':-102,'洗牌':-103}
ITEM={v:k for k,v in CODE.items()}
LIFE=1000
NONE=-999
MODEL='7e8d510c772ab52e2e7674fd6820e2fc2e1d4d882254dabaf131e6b92662920d'


class Planner:
    def __init__(self,cfg):
        self.mode=cfg.mode
        self.budget=cfg.budget
        self.lib=C.CDLL(str(WORK/(cfg.version+'.dll')))
        args=[C.POINTER(C.c_short),C.c_int,C.POINTER(C.c_float),C.c_int]
        self.lib.choose.argtypes=args+[C.c_int,C.c_int,C.c_uint32,C.POINTER(C.c_float)]
        self.lib.choose.restype=C.c_int
        self.lib.predict.argtypes=args+[C.POINTER(C.c_float)]
        self.lib.predict.restype=C.c_int
        path=WORK/'critic/value.bin'
        assert sha(path)==MODEL
        blob=path.read_bytes()
        self.weights=(C.c_float*(len(blob)//4)).from_buffer_copy(blob)

    def raw(self,s,stock,base,steps):
        a=public(s,sum(BITS[k] for k in stock))
        payload=(C.c_short*len(a)).from_buffer(a)
        result=(C.c_float*5)()
        act=self.lib.choose(payload,len(a),self.weights,len(self.weights),base,self.budget,
                            1408927+steps*4711,result)
        return act,list(result)

    def choose(self,s,stock,a,item,pick,steps,log):
        if (len(s.tiles)>60 or s.kinds>24 or any(t.kind<0 for t in s.tiles)
                or a.options and a.options[0].route_moves>=0):
            return
        if item=='复活':
            if not 0<=pick<len(s.tiles):return
            base=LIFE+pick
        elif item:base=CODE[item]
        elif pick is None:return
        else:base=pick
        slot=len(s.bar)
        moved='移出' not in stock
        # Preserve known clears and the strong opening policy. The learned
        # evaluator estimates survival, not the value of a new intervention.
        if not item and (slot<3 or slot==6 or lifeline.routes(s)):
            return
        if not moved and slot<(5 if self.mode in ('joint','late') else 4):
            return
        act,(old,q,n,both,deep)=self.raw(s,stock,base,steps)
        assert n<=self.budget
        log['roots']+=1
        log['both']+=int(both)
        log['nodes']+=int(n)
        log['deep']=max(log['deep'],int(deep))
        if act==NONE or act==base or old<0:
            return
        # The carry control runs the same search in shadow; it uses the
        # same reserve proposal, but never follows a tree override.
        if self.mode in ('old','carry') or self.mode=='late' and not moved:
            return
        margin=.012
        if not moved:
            margin=.18 if act in (CODE['洗牌'],CODE['撤回']) else .085
        if item=='复活':
            margin=.085
        if q-old<=margin:return
        if act in ITEM:
            return ITEM[act],None
        if act>=LIFE:return '复活',act-LIFE
        if act<0:
            assert -len(s.out)<=act and s.out[-act-1]
        else:
            assert act<len(s.tiles) and s.tiles[act].lit and act!=s.held
        return None,act
