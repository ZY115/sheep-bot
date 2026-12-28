"""Public single-position export of the actor. No judge or simulation state."""
from array import array
import ctypes as c
import json
from foundation import WORK,HERE,public,BITS,sha
from predict import T,D,visible_subset,load_path

Ptr=c.POINTER(c.c_short)


class Policy:
    def __init__(self,label,weights):
        assert label.isalnum() and weights.isalnum()
        path=WORK/(label+'.dll')
        assert sha(path)==json.loads(path.with_suffix('.json').read_text())['program']
        self.lib=c.CDLL(str(path))
        self.lib.start_policy.argtypes=[D,c.c_int]
        self.lib.actor_input.argtypes=[Ptr,c.c_int,Ptr,c.c_int,c.c_int,c.POINTER(c.c_int),c.POINTER(c.c_byte),D]
        self.codes=(c.c_int*64)()
        self.width=256 if label.startswith('prospect') else 128
        self.raw=(c.c_byte*(64+64*self.width))()
        self.results=(T*(64+6))()
        p=load_path(weights)
        fit=json.loads((p.parent/'fit.json').read_text())
        assert self.width==fit.get('width_input',128)
        assert sha(p)==fit['export'] and fit['args']['width']==128
        raw=p.read_bytes()
        coeff=(T*(len(raw)//4)).from_buffer_copy(raw)
        assert self.lib.start_policy(coeff,len(coeff))==1

    def run(self,s,stock):
        q=visible_subset(s)
        if q is None or len(q.tiles)>122 or sum(int(t.lit) for t in q.tiles)+sum(q.out)+3>64 or not 0<q.kinds<=24 or len(q.past)>360 or len(q.bar)>6:return 0
        if q.last>=0 and (q.last>=len(q.past) or q.past[q.last][3]<0):return 0
        raw=public(q,sum(BITS[k] for k in stock))
        packet=(c.c_short*len(raw)).from_buffer(raw)
        h=array('h',(u for v in q.past for u in v))
        if not h:h.append(0)
        past=(c.c_short*len(h)).from_buffer(h)
        n=self.lib.actor_input(packet,len(packet),past,len(q.past),q.last,self.codes,self.raw,self.results)
        if n<0:raise ValueError('malformed public observation')
        return n

    def estimate(self,s,stock):
        n=self.run(s,stock)
        return dict(zip(self.codes[:n],self.results[:n])),self.results[n:n+6] if n else []
