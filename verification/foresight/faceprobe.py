"""Evaluate a reveal, conditional follow-up and the price of an undo.

Log is scoped to one game. A protected probe is re-observed after exactly one
tap, even when the first choice agrees with the incumbent's multi-tap batch.
"""
from array import array
import ctypes as c
import json
from foundation import WORK,sha,public,BITS
from control import M,U,S,R,Action,STOP,six_distinct,inv
from predict import T,D,visible_subset,load_path
from visibility import repair
import lifeline


class Piles:
    def __init__(self,library,weights):
        assert library.isalnum() and weights.isalnum()
        path=WORK/(library+'.dll')
        assert sha(path)==json.loads(path.with_suffix('.json').read_text())['program']
        self.lib=c.CDLL(str(path))
        ptr=c.POINTER(c.c_short)
        self.lib.connect.argtypes=[D,c.c_int]
        self.lib.predict_piles.argtypes=[ptr,c.c_int,ptr,c.c_int,c.c_int,c.c_int,D,c.c_int]
        self.lib.test_context.argtypes=[c.POINTER(c.c_byte),c.c_int,D]
        loc=load_path(weights)
        cfg=json.loads((loc.parent/'fit.json').read_text())
        assert sha(loc)==cfg['weights'] and cfg['layout']==[64,96,48,144,96,48,1]
        a=loc.read_bytes();w=(T*(len(a)//4)).from_buffer_copy(a)
        assert self.lib.connect(w,len(w))==1
        self.output=(T*(40*56))()

    def estimate(self,s,stock,guard=1):
        q=visible_subset(repair(s,area=1))
        if q is None or len(q.tiles)>56 or q.kinds>18 or len(q.bar)>5 or len(q.past)>360:return {}
        if any(k<0 or k>=q.kinds for _,_,_,k in q.past):return {}
        raw=public(q,sum(BITS[k]for k in stock))
        packet=(c.c_short*len(raw)).from_buffer(raw)
        history=array('h',(v for x in q.past for v in x))
        if not history:history.append(0)
        past=(c.c_short*len(history)).from_buffer(history)
        n=self.lib.predict_piles(packet,len(packet),past,len(q.past),q.last,guard,self.output,56)
        if n<0:raise ValueError('invalid pile observation')
        return {int(self.output[i]):self.output[i:i+40]for i in range(0,40*n,40)}


def options(p):
    p.add_argument('--posterior')
    p.add_argument('--face',default='face12')
    p.add_argument('--probe-from',type=int,default=4)
    p.add_argument('--probe-to',type=int,default=5)
    p.add_argument('--probe-gain',type=float,default=.1)
    p.add_argument('--probe-hit',type=float,default=.18)
    p.add_argument('--probe-items',type=int,default=1)
    p.add_argument('--probe-back',type=int,default=0)
    p.add_argument('--probe-weight',type=float,default=.5)
    p.add_argument('--probe-reserve',type=float,default=0.)
    p.add_argument('--probe-free',action='store_true')
    p.add_argument('--probe-shadow',action='store_true')


class Controller:
    def __init__(self,cfg):
        self.net=Piles(cfg.posterior,cfg.face)

    def choose(self,cfg,s,stock,a,chosen,log):
        n=len(s.bar)
        if log.pop('pending',0):
            log['returned']+=1
            if lifeline.routes(s):
                log['follow']+=1
                return chosen
            if U in stock and s.last>=0 and cfg.probe_back>=1 and (cfg.probe_back>=2 or n==6):
                if inv.after_undo(s) is not None:
                    log['miss_back']+=1
                    return Action(U)
        if (s.fog or not cfg.probe_from<=n<=cfg.probe_to or n>=6 or chosen.item==STOP or
            not a.options or len(s.past)<8 or not any(t.lit and t.pile>0 for t in s.tiles)):return chosen
        if chosen.item and cfg.probe_items==0:return chosen
        if cfg.probe_free and U not in stock:return chosen
        vals=self.net.estimate(s,stock)
        if not vals:return chosen
        log['face_roots']+=1
        log['face_arms']+=len(vals)
        log['face_pmax']+=max(round(v[8]*10000)for v in vals.values())
        if cfg.probe_shadow:return chosen
        allowed={k:v for k,v in vals.items()if not v[7] and not six_distinct(s,k)}
        if not allowed:return chosen
        def score(row):
            return (row[8]+cfg.probe_weight*(row[10]+.4*row[11])+.08*row[9]
                    +cfg.probe_reserve*row[15])
        top=max(allowed,key=lambda i:(score(allowed[i]),i==chosen.pick,-i))
        win=allowed[top]
        if chosen.item and cfg.probe_items==1 and U not in stock:return chosen
        if chosen.item==U and cfg.probe_items<3:return chosen
        if win[8]<cfg.probe_hit:return chosen
        other=score(vals[chosen.pick]) if chosen.pick in vals else 0.
        if top!=chosen.pick and score(win)-other<cfg.probe_gain:return chosen
        if chosen.pick==top and not cfg.probe_back:return chosen
        if U in stock and cfg.probe_back and s.tiles[top].x<1000:
            log['pending']=1
            log['once']=1
        if top!=chosen.pick:
            log['face_edits']+=1
            if chosen.item:log['deferred']+=1
        return Action(None,top)
