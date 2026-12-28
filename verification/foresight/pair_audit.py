"""Validate the paired critic and diagnose interventions on held-out training deals."""
import sys
import numpy as np
from counter import held,group
from predict import Critic,D,c,load_path


def infer_pair(label,name,x,start,check=False):
    net=Critic(label,name)
    anchor=np.repeat(start,np.diff(np.r_[start,len(x)]))
    pred=np.empty((len(x),16),dtype='f')
    refs=np.ascontiguousarray(x[anchor])
    net.lib.pairs.argtypes=[D,D,c.c_int,D]
    for i in range(0,len(x),4096):
        assert net.lib.pairs(x[i:].ctypes.data_as(D),refs[i:].ctypes.data_as(D),
                             min(4096,len(x)-i),pred[i:].ctypes.data_as(D))==1
    if check:
        raw=np.fromfile(load_path(name),'<f4')
        z=np.clip((x[:1200]-raw[:416])/raw[416:832],-10,10)
        q=832
        for a,b in [(416,192),(192,96),(384,128),(128,64),(64,16)]:
            if a==384:
                base=z[anchor[:len(z)]]
                z=np.concatenate([z,base,z-base,np.abs(z-base)],axis=1)
            weight=raw[q:q+a*b].reshape(a,b);q+=a*b
            bias=raw[q:q+b];q+=b
            u=z@weight+bias
            p=1/(1+np.exp(-np.clip(u,-32,32)))
            z=p if b==16 else u*p
        assert q==len(raw)
        error=float(np.abs(z-pred[:len(z)]).max())
        print('pair maximum numerical delta',error,flush=True)
        assert error<.0001
    return pred


def report(label,name):
    d,x,start=held(name)
    p=infer_pair(label,name,x,start,True)
    v=(p[:,:8]-p[:,8:])@np.array([.65,.14,.04,.04,.03,.02,.08,0.])
    v[start]=0
    w=(d[:,16]==0).astype('i')
    g=group(d[:,8])
    n=d[start,6]
    ids=start[:,None]+np.arange(14)
    idx=np.where(np.arange(14)<n[:,None],ids,start[:,None])
    head=x[start]
    slots=head[:,101]
    kinds=g[start]
    print('held',len(start),'roots and',len(d),'arms')
    def check(desc,allow,mask,threshold=.02):
        scores=np.where(allow,v,-1e6)
        scores[start]=-1e6
        top=idx[np.arange(len(n)),scores[idx].argmax(1)]
        m=mask&(scores[top]>threshold)&(top!=start)
        delta=w[top[m]]-w[start[m]]
        if not len(delta):return
        print(desc,'changes',int(m.sum()),'gain/loss',int((delta>0).sum()),int((delta<0).sum()),
              'net',int(delta.sum()),'left gain',round(float((d[start[m],16]-d[top[m],16]).mean()),3))
    check('all',g!='',slots>=2)
    for t in 'PUMSR':
        check(t,g==t,slots>=2)
    for i in range(4):check('clear '+str(i),g!='',head[:,293]==i)
    for i in range(3,7):check('slot '+str(i),g!='',slots==i)
    check('vs first M',g!='',kinds=='M')
    check('replace hit',g!='',head[:,309]==1)
    check('delay',(g=='P')&(x[:,309]==0),head[:,309]==1)
    check('probe',x[:,350]>0,head[:,350]==0)
    check('early M',g=='M',(kinds=='P')&(head[:,293]==0),-.1)
    check('early S',g=='S',(kinds=='P')&(head[:,293]==0)&(head[:,106]==0),-.1)
    check('conservative',g!='',slots>=2,.07)


if __name__=='__main__':report(*sys.argv[1:])
