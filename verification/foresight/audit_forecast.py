"""Independent numerical reference and grouped training validation for simulated branches."""
import numpy as np
import json,sys
from foundation import WORK
from analog import Voters,load_path,D
from counter import held,group


def read(names):
    name=names.split('+')[0]
    meta=json.loads((load_path(name).parent/'fit.json').read_text())
    args=meta['args']
    d,x,start=held(name)
    pieces=[]
    for i in range(0,args['limit'],16):
        r=np.fromfile(WORK/args['future']/(str(i)+'.bin'),'<i2').reshape(-1,74)
        pieces.append(r[r[:,0]%10==9])
    r=np.concatenate(pieces)
    assert (d[:,:9]==r[:,:9]).all()
    y=r[:,10:].view('<f2').astype('f')
    if args['flat']:y*=0.
    z=np.ascontiguousarray(np.column_stack([x,y]),'f')
    return d,z,start,0 if args['flat'] else 6


def numpy_score(name,x,index):
    src=np.fromfile(load_path(name),'<f4')
    u=np.clip((x-src[:480])/src[480:960],-10,10)
    off=960
    for a,b in [(480,160),(160,80),(240,96),(96,48),(48,8)]:
        if a==240:
            ref=u[index]
            diff=np.abs(u-ref)
            u=np.concatenate((np.column_stack((u,ref,diff)),np.column_stack((ref,u,diff))))
        w=src[off:off+a*b].reshape(a,b);off+=a*b
        bias=src[off:off+b];off+=b
        u=u@w+bias
        if b!=8:u/=1.+np.exp(-np.clip(u,-32,32))
    assert off==len(src)
    p,q=np.split(np.exp(np.clip(u,-70,70)),2)
    return np.column_stack((p/(1+p+q),q/(1+p+q)))


def model(label,names,x,index,samples):
    voter=Voters(label,names,samples)
    out=np.empty((len(x),20),dtype='f')
    for i in range(0,len(x),8192):
        a=x[i:i+8192]
        b=np.ascontiguousarray(x[index[i:i+8192]])
        assert voter.lib.paired_scores(a.ctypes.data_as(D),b.ctypes.data_as(D),len(a),out[i:].ctypes.data_as(D))==1
    t=min(2048,len(x))
    normal=np.mean([numpy_score(name,x[:t],index[:t]) for name in names.split('+')],axis=0)
    error=float(np.abs(out[:t,:16]-normal).max())
    print('numerical max delta',error,flush=True)
    assert error<.0001 and np.isfinite(out).all()
    rev=np.empty((t,20),dtype='f')
    r=np.ascontiguousarray(x[index[:t]])
    assert voter.lib.paired_scores(r.ctypes.data_as(D),x.ctypes.data_as(D),t,rev.ctypes.data_as(D))==1
    assert np.max(abs(rev[:,16]+out[:t,16]))<1.e-6
    return out


def report(lib,names):
    d,x,st,samples=read(names)
    n=d[st,6]
    anchor=st.repeat(n)
    o=model(lib,names,x,anchor,samples)
    row=np.arange(len(st))
    t=np.arange(14)
    indices=st[:,None]+np.where(t<n[:,None],t,0)
    root=x[st]
    before=d[st,16]
    family=group(d[:,8])
    val=o[:,16]-.3*o[:,17]
    def check(label,ok,rooted,margin=.015):
        priority=np.where(ok,val,-100.)
        priority[st]=-100.
        best=indices[row,priority[indices].argmax(1)]
        pick=rooted&(priority[best]>margin)
        win=(d[best,16]==0).astype('i')-(before==0)
        diff=win[pick]
        if not len(diff):return
        print(label.ljust(15),len(diff),'up/down',int((diff>0).sum()),int((diff<0).sum()),
              'net',int(diff.sum()),'groups',round(float(np.mean((before-d[best,16])[pick])),2))
    print(len(st),'validation comparisons with',len(x),'arms')
    eligible=root[:,101]>=3
    for margin in [.0,.01,.02,.03,.06]:check('all '+str(margin),family!='',eligible,margin)
    for t in 'PMSUR':check(t,family==t,eligible)
    for i in range(4):check('routes '+str(i),family!='',root[:,293]==i)
    for i in range(3,7):check('slot '+str(i),family!='',root[:,101]==i)
    check('delayed',(family=='P')&(x[:,309]==0),root[:,309]==1,.005)
    check('probe',x[:,350]>0,root[:,350]==0,.005)
    check('early M',family=='M',(family[st]=='P')&(root[:,293]==0),.005)
    check('early S',family=='S',(family[st]=='P')&(root[:,293]==0)&(root[:,106]==0),.005)


if __name__=='__main__':report(*sys.argv[1:])
