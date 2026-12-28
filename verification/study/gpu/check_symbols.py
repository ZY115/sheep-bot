"""Validate the public C++ probabilities, counts, and ordering on identical inputs."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from symbols import Regressor,Observations


@torch.no_grad()
def verify(model,folder,result,games,stride):
    ref=np.fromfile(result,dtype='<f4').reshape(-1,42)
    data=Observations(folder,games)
    n=len(ref)
    which=np.arange(n)*stride
    assert len(which) and which[-1]<data.n
    net=Regressor()
    net.load_state_dict(torch.load(model,map_location='cpu',weights_only=True))
    net.eval()
    torch.set_num_threads(2)
    # Native torch on CPU, no autocast, no mixed precision. C++ reads the
    # identical binary16 observation file. Neither process reads truth.
    predicted=[]
    for a in range(0,n,512):
        take=which[a:a+512]
        mask=np.arange(20)[None,:]<data.sizes[take,None]
        idx=np.where(mask,data.starts[take,None]+np.arange(20)[None,:],0)
        x=torch.tensor(data.rows[idx,2:].view('<f2'),dtype=torch.float32)
        x.masked_fill_(~torch.from_numpy(mask[:,:,None]),0.)
        z,count,frac=net(x,torch.from_numpy(mask))
        y=torch.stack((count.exp(),count.exp()*frac.sigmoid()),1)
        predicted.append(torch.cat((y,z.softmax(1).flatten(1)),1).numpy())
    other=np.concatenate(predicted)
    assert np.isfinite(other).all() and np.isfinite(ref).all()
    errors=np.abs(other-ref)
    info=dict(samples=n,classes=int(data.sizes[which].sum()),stride=stride,
              max_count=float(errors[:,:2].max()),max_probability=float(errors[:,2:].max()))
    a,b=(z[:,2:].reshape(n,20,2) for z in [other,ref])
    for k,key in enumerate(['fresh','lit']):
        ix=a[:,:,k].argmax(1);iy=b[:,:,k].argmax(1)
        regret=a[np.arange(n),ix,k]-a[np.arange(n),iy,k]
        info[key+'_different']=int((ix!=iy).sum())
        info[key+'_max_gap']=float(regret.max())
    assert info['max_probability']<2.e-4 and info['max_count']<5.e-4
    print(json.dumps(info),flush=True)
    return info


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('model','folder','result'):p.add_argument(key,type=Path)
    p.add_argument('--games',type=int,default=512)
    p.add_argument('--stride',type=int,default=1)
    a=p.parse_args()
    verify(a.model,a.folder,a.result,a.games,a.stride)
