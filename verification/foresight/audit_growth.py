"""Numerical, ordering and split tests independent of the CUDA implementation."""
import numpy as np
import sys
import json
from foundation import WORK,sha,plan48
from duelist import Recovery,D,load_path
from growth import PER


def data(name,limit=60000):
    fit=json.loads((load_path(name).parent/'fit.json').read_text())
    cfg=fit['args'];src=WORK/cfg['source']
    rows=[];n=0
    for i in range(0,cfg['count']*PER,16):
        v=np.fromfile(src/(str(i)+'.bin'),'<i2').reshape(-1,572)
        k=v.view('<i4')[:,0]
        assert (k>=i).all() and (k<i+16).all()
        u=v[k%20==19]
        if len(u):
            assert (u[:,5]+u[:,6]==u[:,17]+u[:,18]).all()
            rows.append(u)
            n+=len(u)
        if n>=limit:break
    a=np.concatenate(rows)
    x=a[:,28:].view('<f2').astype('f')
    return a[:,:28],np.ascontiguousarray(np.column_stack((x[:,:96],x[:,96:320]))),np.ascontiguousarray(np.column_stack((x[:,:96],x[:,320:])))


def reference(name,x,y):
    fit=json.loads((load_path(name).parent/'fit.json').read_text())
    v=np.fromfile(load_path(name),'<f4')
    z=np.clip((np.concatenate((x,y))-v[:320])/v[320:640],-10,10)
    if fit['args']['flat']:z[:,256:]=0.
    if fit['args']['no_prior']:z[:,242:246]=0.
    offset=640
    for a,b in [(320,160),(160,80),(240,96),(96,48),(48,8)]:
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


def check(lib,names):
    base=names.split('+')[0]
    h,x,y=data(base)
    scores=Recovery(lib,names,4)
    if scores.flags:
        net=np.fromfile(load_path(base),'<f4')
        for a in (x,y):
            if scores.flags&1:a[:,256:]=net[256:320]
            if scores.flags&2:a[:,242:246]=net[242:246]
    def evaluate(a,b):
        out=np.empty((len(a),20),dtype='f')
        for i in range(0,len(a),8192):
            t=a[i:i+8192]
            assert scores.lib.paired_scores(t.ctypes.data_as(D),b[i:].ctypes.data_as(D),len(t),out[i:].ctypes.data_as(D))==1
        return out
    o=evaluate(y,x)
    size=min(2048,len(x))
    z=evaluate(x[:size],y[:size])
    assert np.max(abs(z[:,16]+o[:size,16]))<1.e-6
    assert np.max(abs(evaluate(x[:size],x[:size])[:,16]))<1.e-6
    ref=np.mean([reference(w,y[:size],x[:size]) for w in names.split('+')],axis=0)
    err=float(np.max(abs(o[:size,:16]-ref)))
    print('pairs',len(x),'max error',err,'antisymmetry OK')
    assert err<.0001 and np.isfinite(o).all()
    gain=(h[:,17]==0).astype('i')-(h[:,5]==0).astype('i')
    for label,mask in [('all',h[:,4]!=h[:,16]),('P',(h[:,16]>=-24)&(h[:,16]<1000)),
            ('M',h[:,16]==-101),('S',h[:,16]==-103),('U',h[:,16]==-102),('R',h[:,16]>=1000)]:
        for t in [.002,.012,.025]:
            k=mask&(o[:,16]-.3*o[:,17]>t)
            if k.any():print(label,t,int(k.sum()),int((gain[k]>0).sum()),int((gain[k]<0).sum()),int(gain[k].sum()))


if __name__=='__main__':check(*sys.argv[1:])
