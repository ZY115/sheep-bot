"""Check the public posterior against an independent float32 implementation."""
from foundation import WORK,sha,json,sys
from predict import load_path,D
from faceprobe import Piles
import ctypes as c
import numpy as np


def audit(label,name):
    path=load_path(name);net=Piles(label,name)
    fit=json.loads((path.parent/'fit.json').read_text())
    folder=WORK/fit['args']['source']
    data=np.concatenate([np.fromfile(folder/(str(i)+'.bin'),'i1').reshape(-1,1296)
                         for i in range(0,16*6,16)])
    x=np.ascontiguousarray(data[:,16:].reshape(-1,20,64))
    y=np.fromfile(path,'<f4')
    ptr=c.POINTER(c.c_byte)
    def call(a):
        out=np.empty((len(a),20),'f')
        assert a.flags.c_contiguous and net.lib.test_context(a.ctypes.data_as(ptr),len(a),out.ctypes.data_as(D))==1
        return out
    z=call(x)
    assert abs(z.sum(1)-1.).max()<1e-5
    p=np.clip((x-y[:64])/y[64:128],-12,12)
    offset=128
    def dense(v,n):
        nonlocal offset
        m=v.shape[-1]
        w=y[offset:offset+m*n].reshape(m,n)
        offset+=m*n
        b=y[offset:offset+n];offset+=n
        a=v@w+b
        return a if n==1 else a/(1+np.exp(np.clip(-a,-60,60)))
    h=dense(dense(p,96),48)
    valid=(x[:,:,26]>0)|(x[:,:,0]>0)|(x[:,:,1]>0)
    m=valid[:,:,None]
    mean=(h*m).sum(1,keepdims=True)/m.sum(1,keepdims=True).astype('f')
    mx=np.where(m,h,-10000.).max(1,keepdims=True)
    v=np.concatenate([h,np.broadcast_to(mean,h.shape),np.broadcast_to(mx,h.shape)],2)
    a=dense(dense(dense(v,96),48),1)[:,:,0]
    a=np.where(valid,a,-10000.)
    ref=np.exp(a-a.max(1,keepdims=True))
    ref/=ref.sum(1,keepdims=True)
    error=float(np.abs(z-ref).max())
    assert offset==len(y) and error<.0001
    order=np.random.default_rng(8215).random((len(x),20))
    index=np.arange(20)[None,:]
    order=np.where(index<x[:,0,6:7],order,index+1)
    rp=order.argsort(1)
    x2=x[np.arange(len(x))[:,None],rp]
    err=float(abs(call(x2)-np.take_along_axis(z,rp,axis=1)).max())
    assert err<.0001
    print('posterior',name,len(x),'max error',error,'permutation error',err,flush=True)


if __name__=='__main__':
    audit(*sys.argv[1:])
