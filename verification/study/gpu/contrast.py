"""Identify same-state, same-deal alternatives that change a terminal result.
Only public, pre-action features go to the tree learner; IDs are used for
separating whole games and weighting repeated decisions in one trajectory.
"""
import argparse
import csv
from pathlib import Path
import hashlib
import json
import numpy as np

B=32
D=320
SUB=65536
NAMES=('duals-train','duals-check')


def signature(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def cases(source,train):
    # Dissimilar results are efficient samples for estimating the direction
    # of the difference conditional on it being nonzero. No matched sample
    # is used as an input to the public controller.
    with (source/'cases.csv').open() as f:
        data=list(csv.DictReader(f))
    n=SUB if train else 4096
    params=json.loads((source/'params.json').read_text())
    assert len(data)==n==params['games']
    assert all(int(r['case'])==i for i,r in enumerate(data))
    game=np.array([[int(r[k]) for k in ('n','steps','win','sites')] for r in data],dtype=np.int32)
    records=np.memmap(source/'sites',mode='r',dtype='<i4').reshape(-1,38)
    ix=records[:,0]
    assert len(records)==game[:,3].sum() and (np.diff(ix)>=0).all()
    assert np.array_equal(np.bincount(ix,minlength=n),game[:,3])
    moves=records[:,8:].reshape(-1,5,6)
    ok=moves[:,:,0]>=0
    won=moves[:,:,3]==game[ix,0,None]
    assert np.array_equal(game[ix,1],moves[:,0,3])
    assert np.array_equal(game[ix,2],won[:,0])
    assert np.array_equal(ok,np.arange(5)<records[:,3,None])
    assert np.array_equal(moves[:,:4,0][ok[:,:4]],np.broadcast_to(np.arange(4),ok[:,:4].shape)[ok[:,:4]])
    changed=(won[:,1:4]!=won[:,0,None])&ok[:,1:4]
    shards=sorted(source.glob('features-*')) if train else [source/'features']
    assert shards
    x=[];y=[];offset=0
    for s in shards:
        z=np.memmap(s,mode='r',dtype='<f2').reshape(-1,5,D)
        end=offset+len(z)
        eligible=(z[:,0,224]==1)
        idx,rank=np.where(changed[offset:end]&eligible[:,None])
        rank+=1
        part=idx+offset
        old=z[idx,0,:]
        other=z[idx,rank,:]
        assert (other[np.arange(len(other)),224+rank]==1).all()
        x.append(np.stack([old,other],axis=1))
        y.append(np.stack([ix[part],part,rank,records[part,1],won[part,rank]],axis=1))
        offset=end
    assert offset==len(records)
    X=np.concatenate(x,axis=0)
    labels=np.concatenate(y,axis=0).astype('<i4')
    assert np.isfinite(X).all() and np.max(np.abs(X))<1024
    meta=dict(n=n,seed=params['seed'],positions=len(ix),flips=int(changed.sum()),accepted=len(X),
              deals=len(np.unique(labels[:,0])),wins=int(labels[:,-1].sum()),
              inputs={p.name:signature(p) for p in [source/'cases.csv',source/'sites',*shards]})
    print(source,len(X),meta['deals'],meta['wins'],flush=True)
    return labels,X,meta


def column(X,k):
    j=k%D
    if k<2*D:return X[:,k//D,j].astype(np.float32)
    return X[:,1,j].astype(np.float32)-X[:,0,j].astype(np.float32)


def cuts(values):
    v,c=np.unique(values,return_counts=True)
    if len(v)<2:return np.array([],dtype=np.float32)
    mids=(v[:-1]+v[1:])*.5
    if len(v)<=B:return mids
    # Reserve capacity for rare binary events and both neighbours of zero.
    indices=np.searchsorted(c.cumsum(),np.linspace(0,len(values)-1,B-3))
    nb=np.searchsorted(v,0.)
    use=np.unique(np.clip(np.r_[indices,nb-1,nb],0,len(mids)-1))
    assert len(use)<B
    return mids[use]


def prepare(src,dest):
    dest.mkdir(parents=True,exist_ok=False)
    learn,X,meta=cases(src/NAMES[0],True)
    test,Y,check=cases(src/NAMES[1],False)
    assert meta['seed']!=check['seed']
    # Last independent 1/8 of practice deals by residue as development fold.
    # No cases from the 4096 held-out games enter bin calculation or fitting.
    valid=learn[:,0]%8==7
    meta['development']=int(valid.sum())
    y=np.vstack([learn,test])
    split=np.r_[valid.astype(np.int32),np.full(len(Y),2,dtype=np.int32)]
    data=np.column_stack((y,split)).astype('<i4')
    data.tofile(dest/'y.bin')
    borders=np.zeros((D*3,B),dtype='<f4')
    n=0
    with (dest/'x.bin').open('wb') as out:
        for j in range(3*D):
            a=column(X,j)
            t=cuts(a[~valid])
            b=np.searchsorted(t,np.r_[a,column(Y,j)],side='left')
            borders[j,0]=len(t)
            borders[j,1:len(t)+1]=t
            out.write(b.astype(np.uint8).tobytes())
            n+=bool(len(t))
    borders.tofile(dest/'cuts.bin')
    raw=dict(x=signature(dest/'x.bin'),y=signature(dest/'y.bin'),cuts=signature(dest/'cuts.bin'))
    params=dict(train=meta,check=check,rows=len(y),features=3*D,variable=n,bins=B,output=raw)
    (dest/'manifest.json').write_text(json.dumps(params,indent=2)+'\n')
    print(len(y),'pairs',n,'varying columns',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('src',type=Path)
    p.add_argument('dest',type=Path)
    a=p.parse_args()
    prepare(a.src,a.dest)
