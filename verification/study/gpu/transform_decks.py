"""Dihedral augmentation for synthetic surface decks.

Axes are fixed in advance. A transform does not look at the private extent
of an individual game. No changes to the cover relations or reveal table.
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np

WIDTH=2+19*288


def transform(a,d):
    code=d[:,None]
    z=a[:,4::19]
    h=a[:,3::19]
    live=np.arange(288)[None,:]<a[:,:1]
    x,y=z&127,(z>>7)&127
    if x.max()>56 or y.max()>72:raise ValueError('outside fixed rectangle')
    x=np.where(code&1,56-x,x)
    y=np.where(code&2,72-y,y)
    x,y=np.where(code&4,y,x),np.where(code&4,x,y)
    z[:]=np.where(live,(z&~16383)+128*y+x,0)
    depth=(z>>14)&255
    pile=z>>22
    width=np.minimum(x,56-x)
    guess=np.where(y>=52,4,np.where(width<6,7,np.where(width<11,14,24)))
    h[:]=np.where(live,np.where(pile,pile+1,np.maximum(1,guess-depth)),0)


def make(a):
    src=np.memmap(a.src,mode='r',dtype='<i4').reshape(-1,WIDTH)
    if a.count<1 or a.start<0 or a.start+a.count>len(src):raise ValueError('subset')
    rng=np.random.default_rng(a.seed)
    d=rng.integers(0,8,size=a.count)
    d[rng.uniform(size=a.count)<a.keep]=0
    original=hashlib.sha256()
    result=hashlib.sha256()
    meta=a.out.with_suffix('.json')
    if meta.exists():raise FileExistsError(meta)
    with a.out.open('xb') as stream:
        for i in range(0,a.count,512):
            ids=d[i:i+512]
            source=src[a.start+i:a.start+i+len(ids)]
            original.update(source)
            p=source.copy()
            transform(p,ids)
            # Original geometry must be reconstructed for all unaltered
            # records and every non-geometric field must agree exactly.
            if not np.array_equal(p[ids==0],source[ids==0]):raise ValueError('identity')
            q=p.copy()
            for k in (3,4):q[:,k::19]=source[:,k::19]
            if not np.array_equal(q,source):raise ValueError('unexpected mutation')
            result.update(p)
            stream.write(p)
    details=dict(source=a.src.name,source_sha256=original.hexdigest(),start=a.start,count=a.count,
                 distribution=np.bincount(d,minlength=8).tolist(),seed=a.seed,keep=a.keep,
                 result=result.hexdigest(),axes=[56,72])
    meta.write_text(json.dumps(details,indent=2)+'\n')
    print(details)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('src',type=Path)
    ap.add_argument('out',type=Path)
    ap.add_argument('--start',type=int,default=0)
    ap.add_argument('--count',type=int,default=32768)
    ap.add_argument('--seed',type=int,default=1876411739)
    ap.add_argument('--keep',type=float,default=.5)
    make(ap.parse_args())
