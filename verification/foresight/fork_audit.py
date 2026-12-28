"""Independent CPU inference check, plus held-deal intervention diagnostics."""
from fork_learn import data
from foundation import WORK,HERE,sha,sys,json
from types import SimpleNamespace
from duelist import Recovery
from predict import load_path,D
import numpy as np


def network(name,x,y):
    v=np.fromfile(load_path(name),'<f4')
    width=x.shape[1]
    z=np.clip((np.concatenate((x,y))-v[:width])/v[width:width*2],-10,10)
    offset=width*2
    for a,b in [(width,160),(160,80),(240,96),(96,48),(48,8)]:
        if a==240:
            u,w=np.split(z,2)
            z=np.column_stack((z,np.concatenate([w,u]),np.tile(np.abs(u-w),(2,1))))
        weights=v[offset:offset+a*b].reshape(a,b);offset+=a*b
        bias=v[offset:offset+b];offset+=b
        z=z@weights+bias
        if b!=8:z/=1+np.exp(-np.clip(z,-32,32))
    assert offset==len(v)
    pos,neg=np.split(np.exp(np.clip(z,-70,70)),2)
    return np.column_stack((pos/(1+pos+neg),neg/(1+pos+neg)))


def audit(lib,names):
    base=names.split('+')[0]
    meta=json.loads((load_path(base).parent/'fit.json').read_text())
    args=SimpleNamespace(**meta['args'])
    h,x,y,st,num,tr,info=data(args)
    assert info['raw']==meta['raw']
    idx=st[~tr]
    width=num[~tr]
    ix=np.flatnonzero(np.repeat(~tr,num))
    first=np.repeat(idx,width)
    r=np.ascontiguousarray(x[first],dtype='f')
    test=np.ascontiguousarray(x[ix],dtype='f')
    del x
    net=Recovery(lib,names,4)
    def calc(a,b):
        result=np.empty((len(a),20),dtype='f')
        for i in range(0,len(a),8192):
            part=a[i:i+8192]
            assert net.lib.paired_scores(part.ctypes.data_as(D),b[i:].ctypes.data_as(D),len(part),result[i:].ctypes.data_as(D))==1
        return result
    scores=calc(test,r)
    n=min(3072,len(ix))
    ref=np.mean([network(name,test[:n],r[:n]) for name in names.split('+')],0)
    err=float(np.abs(scores[:n,:16]-ref).max())
    assert err<.0001 and np.isfinite(scores).all()
    assert np.abs(calc(r[:n],test[:n])[:,16]+scores[:n,16]).max()<1.e-6
    print(names,'public comparisons',len(scores),'max error',err,'symmetric',flush=True)
    starts=np.cumsum(width)-width
    picks=starts[:,None]+np.where(np.arange(6)[None,:]<width[:,None],np.arange(6),0)
    code=h[ix,4]
    score=scores[:,16]-.3*scores[:,17]
    card=(code>=-24)&(code<1000)
    children=y[ix]
    wins=(children[:,:,7]==0).astype('i')
    gap=wins-wins[(np.repeat(starts,width))]
    left=children[np.repeat(starts,width),:,7]-children[:,:,7]
    for family,v in [('all',np.ones_like(card)),('cards',card),('M',code==-101),('S',code==-103),('U',code==-102),('R',code>=1000)]:
        z=np.where(v,score,-100)
        best=starts+z[picks].argmax(1)
        for tau in (.005,.015,.03):
            take=best[z[best]>tau]
            changed=gap[take]
            if not len(take):continue
            half=changed.shape[1]//2
            print(family,tau,len(take),'up/down',int((changed>0).sum()),int((changed<0).sum()),
                  'delta per draw',round(float(changed.mean()),5),
                  'original/alternative',round(float(changed[:,:half].mean()),5),
                  round(float(changed[:,half:].mean()),5),'tiles',round(float(left[take].mean()),3))


if __name__=='__main__':audit(*sys.argv[1:])
