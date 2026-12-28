"""Validate the native value, budget, determinism, and public input boundary on Windows."""
import ctypes as C
from types import SimpleNamespace
import numpy as np
from joint_data import WORK, paired, public
from agent import Planner, NONE

def main():
    config=SimpleNamespace(mode='joint',budget=240,version='search')
    planner=Planner(config)
    weights=np.fromfile(WORK/'critic/value.bin',np.float32)
    offset=0
    def read(n):
        nonlocal offset
        offset+=n
        return weights[offset-n:offset]
    mean,scale=read(128),read(128)
    layers=[(read(n*m).reshape(n,m),read(m)) for n,m in [(128,64),(64,32),(32,5)]]
    assert offset==len(weights)
    reference=np.memmap(WORK/'critic/fit.f32',mode='r',dtype='f').reshape(-1,132)
    n=0
    d=0.
    for i in range(3):
        raw=memoryview((WORK/'samples'/(str(i)+'.bin')).read_bytes()).cast('h')
        j=0
        while j<len(raw):
            a=raw[j+4:j+4+raw[j]]
            j+=4+raw[j]
            result=(C.c_float*5)()
            payload=(C.c_short*len(a)).from_buffer_copy(a)
            assert planner.lib.predict(payload,len(a),planner.weights,len(planner.weights),result)
            v=(reference[n,:128]-mean)/scale
            for w,b in layers[:2]:
                v=np.maximum(0,v@w+b)
            w,b=layers[2]
            pred=1/(1+np.exp(-np.clip(v@w+b,-24,24)))
            d=max(d,float(np.max(abs(pred-np.array(result)))))
            n+=1
    assert d<1e-4,d
    print('neural checks',n,'maximum absolute delta',d)
    # Different hidden assignments conditioned on identical observations
    # must be indistinguishable, even during hypothetical shuffle branches.
    def view(k):
        cards=[(10*i,0,2,i) for i in range(6)]+[(10*i,0,1,(k+i)%6) for i in range(6)]
        return paired.Board(cards,k+17).observe()[0]
    x,y=view(1),view(4)
    x.bar=y.bar=[7,8,9,10,11]
    assert public(x,7)==public(y,7)
    a,b=planner.raw(x,{'移出','洗牌'},0,113),planner.raw(y,{'移出','洗牌'},0,113)
    assert a==b and a[1][3]==1
    x.bar.append(12)
    for items,base,allowed in [({'洗牌'},-103,{-103}),({'移出'},-101,{-101}),
                               ({'复活'},1000,set(range(1000,1006))),(set(),NONE,{NONE})]:
        act,stats=planner.raw(x,items,base,111)
        assert act in allowed and stats[2]<=240,(act,stats)
    print('hidden label isolation, stock and legal limits OK')


if __name__=='__main__':
    main()
