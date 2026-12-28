"""Decision-level counterfactual diagnostics. Each paired arm shares a hidden deal.
These sites are correlated and must never be added to the game-level validation."""
from predict import Critic,D,load_path
from foundation import WORK,sys,json
import numpy as np


def held(name):
    args=json.loads((load_path(name).parent/'fit.json').read_text())['args']
    folder=WORK/args['samples']
    parts=[]
    for i in range(0,args['limit'],16):
        d=np.fromfile(folder/(str(i)+'.bin'),'<i2').reshape(-1,440)
        parts.append(d[d[:,0]%10==9])
    d=np.concatenate(parts)
    start=np.flatnonzero(np.r_[True,(d[:-1,0]!=d[1:,0])|(d[:-1,4]!=d[1:,4])])
    n=d[start,6]
    assert (np.diff(np.r_[start,len(d)])==n).all()
    return d[:,:24].astype('i'),d[:,24:].view('<f2').astype('f'),start


def infer(label,name,x):
    net=Critic(label,name)
    pred=np.empty((len(x),16),dtype='f')
    for i in range(0,len(x),8192):
        assert net.lib.inference(x[i:].ctypes.data_as(D),min(8192,len(x)-i),pred[i:].ctypes.data_as(D))==1
    return pred


def group(k):
    return np.select([k==-101,k==-102,k==-103,k>=1000],['M','U','S','R'],default='P')


def diagnose(label,name):
    d,x,start=held(name)
    y=infer(label,name,x)
    q=y@np.array([.46,.20,.06,.03,.035,.025,.04,.05,0.,0.,0.,0.,0.,0.,0.,.10])
    w=(d[:,16]==0).astype('i')
    n=d[start,6]
    bank=start[:,None]+np.arange(14)
    bank=np.where(np.arange(14)<n[:,None],bank,start[:,None])
    top=bank[np.arange(len(n)),q[bank].argmax(1)]
    g=group(d[:,8]);u=g[start];v=g[top]
    change=w[top]-w[start]
    advantage=q[top]-q[start]
    print(name,len(start),'positions',len(x),'actions',w[start].sum(),'wins on reference',flush=True)
    def report(desc,mask):
        a=mask&(advantage>.025)
        if not a.any():return
        b=mask&(advantage>.075)
        print(desc,'changed',int(a.sum()),'up/down',int((change[a]>0).sum()),int((change[a]<0).sum()),
              'mean left delta',round(float((d[start[a],16]-d[top[a],16]).mean()),2),'large',int(b.sum()),int(change[b].sum()))
    report('all',n>0)
    for i in 'PMUSR':
        for j in 'PMUSR':report(i+j,(u==i)&(v==j))
    for k in [0,1,2,3]:report('visible depth '+str(k),x[start,293]==k)
    for k in range(2,7):report(str(k)+' slots',x[start,101]==k)
    report('pre',x[start,106]==1)
    report('post',x[start,106]==0)
    report('hit',x[start,309]==1)
    report('pile',x[top,350]==1)


if __name__=='__main__':
    diagnose(*sys.argv[1:])
