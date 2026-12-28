"""Describe paired interventions by their public ordered-tray consequences.

These are training-distribution diagnostics. Multiple sites on a game and
multiple shuffles at a site are dependent. They are never test-set wins.
"""
from foundation import WORK,sys,json,sha
from growth import PER
import numpy as np
import argparse


def samples(folder,src,replicas,part,mentor):
    path=src/f'{part}.npy'
    assert sha(path)==json.loads(path.with_suffix('.json').read_text())['digest']
    y=np.load(path,allow_pickle=False).reshape(-1,replicas,22)
    a=np.concatenate([np.fromfile(folder/f'{i}.bin','<i4').reshape(-1,326)
                      for i in range(part*PER,(part+1)*PER,16)])
    assert np.array_equal(a[:,:4],y[:,0,:4])
    x=a[:,6:].view('<f2')
    beg=np.flatnonzero(a[:,2]==0)
    num=np.diff(np.r_[beg,len(x)])
    col=beg[:,None]+np.minimum(np.arange(6),num[:,None]-1)
    moves=(a[col,4]==-101)
    # In blocked five-slot positions the data-generating controller often
    # moves immediately. The first-ranked card can still be its alternative.
    card=(a[col,4]>=-24)&(a[col,4]<1000)&(x[col,512]==1)
    if mentor:card&=x[col,110]==1
    else:card[:,1:]=False
    selected=(a[beg,5]==1)&moves.any(1)&card.any(1)
    tap=(beg+card.argmax(1))[selected];move=(beg+moves.argmax(1))[selected]
    z=x[tap,512:552].astype('i')
    assert (z[:,0]==1).all()
    assert np.array_equal(z[:,3],8*(z[:,9]+z[:,10]-z[:,25]-z[:,26])+z[:,11]-z[:,27])
    assert (z[z[:,2]==1,3]==0).all()
    outcome=(y[move,:,7]==0).astype('i')-(y[tap,:,7]==0).astype('i')
    return np.column_stack([a[tap,0],x[tap,116],x[tap,73],x[tap,150],z[:,:8],
                            (y[tap,:,7]-y[move,:,7]).sum(1),outcome]).astype('i')


def run(a):
    assert __debug__ and sys.platform=='win32' and a.path.isalnum() and 0<a.count<=120
    folder=WORK/a.path
    cfg=json.loads((folder/'settings.json').read_text())
    assert cfg['width']==640
    src=WORK/cfg['source']
    k=cfg['requests']['trials']
    mat=np.concatenate([samples(folder,src,k,i,a.mentor) for i in range(a.count)])
    if a.held:mat=mat[mat[:,0]%20==19]
    cols=mat.T
    n,depth,pile=cols[1:4]
    same=cols[6]>0;diff=cols[7];can=cols[5]>0
    groups=[('all',n>0),('commute',same),('commute+undo',same&(cols[9]>0)),
            ('different',~same&can),('natural',~can),('earlier-better',diff>0),
            ('earlier-worse',diff<0),('other-tie',~same&(diff==0))]
    for stage in [3,4,5]:
        for label,match in [('any',n>0),('blocked',depth==0),('one',depth==1),('long',depth>=2)]:
            groups.append((str(stage)+'-'+label,(n==stage)&match))
    for name,subset in groups:
        score=mat[subset,13:]
        if not score.size:continue
        print(name,len(score),'deals',len(set(cols[0][subset])),'recovered/lost',
              int((score>0).sum()),int((score<0).sum()),'delta',round(score.mean(),5),
              'original/alternate',round(score[:,:k//2].mean(),5),round(score[:,k//2:].mean(),5),
              'fewer',round(cols[12][subset].mean()/k,3))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('path')
    p.add_argument('--count',type=int,default=24)
    p.add_argument('--mentor',action='store_true')
    p.add_argument('--held',action='store_true')
    run(p.parse_args())
