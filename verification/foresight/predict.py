"""Thin offline adapter over the public information player library."""
import ctypes as c
import json
from foundation import HERE,WORK,sha,public,BITS
from control import Action,M,U,S,R,STOP
from incomplete import visible_subset

ITEM={M:-101,U:-102,S:-103,STOP:-999}
FLIP={v:k for k,v in ITEM.items()}
T=c.c_float
D=c.POINTER(T)


def key(action):
    if action.item==R:return 1000+action.pick
    if action.item:return ITEM[action.item]
    return action.pick


def action(code):
    if code>=1000:return Action(R,code-1000)
    if code in FLIP:return Action(FLIP[code])
    return Action(None,code)


def load_path(name):
    if name.isalnum() and (WORK/name/'net.bin').is_file():return WORK/name/'net.bin'
    assert name.isalnum()
    return HERE/'models'/name/'net.bin'


class Critic:
    def __init__(self,label,weights):
        assert label.isalnum()
        path=WORK/(label+'.dll')
        assert sha(path)==json.loads(path.with_suffix('.json').read_text())['program']
        self.lib=c.CDLL(str(path))
        self.lib.attach.argtypes=[D,c.c_int]
        self.lib.estimate.argtypes=[c.POINTER(c.c_short),c.c_int,c.POINTER(c.c_int),c.c_int,D,c.c_int]
        self.lib.inference.argtypes=[D,c.c_int,D]
        self.fast=label!='player1'
        if self.fast:self.lib.estimate.argtypes+=[c.c_int,c.c_int,c.c_int]
        self.output=(T*(40*96))()
        self.set(weights)

    def set(self,weights):
        path=load_path(weights)
        fit=json.loads((path.parent/'fit.json').read_text())
        assert sha(path)==fit['weights']
        self.paired=len(fit['layout'])==7
        a=path.read_bytes();v=(T*(len(a)//4)).from_buffer_copy(a)
        if self.lib.attach(v,len(v))!=1:raise ValueError('bad action weights')
        self.model=weights

    def estimate(self,s,stock,order,*,first=-999,protect=0,delay=False):
        q=visible_subset(s)
        if q is None or len(q.tiles)>56 or q.kinds>24 or len(q.bar)>6:return {}
        x=public(q,sum(BITS[k] for k in stock))
        packet=(c.c_short*len(x)).from_buffer(x)
        codes=(c.c_int*max(len(order),1))(*order)
        opt=(first,protect,int(delay)) if self.fast else ()
        count=self.lib.estimate(packet,len(packet),codes,len(order),self.output,96,*opt)
        if count<0:return {}
        return {int(self.output[i]):self.output[i:i+40] for i in range(0,40*count,40)}


def test(label,weights):
    import numpy as np
    critic=Critic(label,weights)
    metadata=json.loads((load_path(weights).parent/'fit.json').read_text())
    folder=WORK/metadata['args']['samples']
    block=np.fromfile(folder/'0.bin','<i2').reshape(-1,440)
    raw=block[:,24:].view('<f2').astype('f')
    coeff=np.fromfile(load_path(weights),'<f4')
    v=np.clip((raw-coeff[:416])/coeff[416:832],-10,10)
    offset=832
    layout=metadata['layout']
    for a,b in zip(layout,layout[1:]):
        w=coeff[offset:offset+a*b].reshape(a,b)
        offset+=a*b
        bias=coeff[offset:offset+b];offset+=b
        v=v@w+bias
        prob=1/(1+np.exp(-np.clip(v,-32,32)))
        v=prob if b==16 else v*prob
    assert offset==len(coeff)
    out=np.empty_like(v)
    assert critic.lib.inference(raw.ctypes.data_as(D),len(v),out.ctypes.data_as(D))==1
    err=float(abs(out-v).max())
    print('independent scores',len(v),'max delta',err,flush=True)
    assert err<.0001


if __name__=='__main__':
    import sys
    test(*sys.argv[1:])
