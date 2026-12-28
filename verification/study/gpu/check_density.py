"""Cross-check the CPU density export against a separate CUDA replay."""
import argparse
from pathlib import Path
import numpy as np
import torch
from conditional import encode, Dataset, Density, K, D

@torch.no_grad()
def compare(args):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    target=np.fromfile(args.reference,dtype='<i4').reshape(-1,1+K*D+K)
    data=Dataset(args.cases)
    op=encode()
    net=Density().cuda()
    net.load_state_dict(torch.load(args.weights,map_location='cuda',weights_only=True))
    n=len(target)
    x,t,m=data.batch(op,torch.arange(n,dtype=torch.int32,device='cuda'))
    y=net(x,m)
    f=target.view('<f4')
    e0=(t.cpu().numpy()!=target[:,0]).sum()
    e1=np.max(np.abs(x.cpu().numpy()-f[:,1:1+K*D].reshape(-1,K,D)))
    e2=np.max(np.abs(y.cpu().numpy()-f[:,-K:]))
    print('active',n,'label / input / policy',e0,e1,e2)
    assert e0==0 and e1<1.e-4 and e2<.001

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for key in ('reference','cases','weights'):parser.add_argument(key,type=Path)
    compare(parser.parse_args())
