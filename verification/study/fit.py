"""CUDA training of portable CPU Net weights from paired continuations.

Example ids contain variable length lists of active sparse rows. Matrix products
are batched on device. No CUDA dependency in the solver. Evaluation splits are
by synthetic training game, never by move.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class Net(nn.Module):
    def __init__(self,src):
        super().__init__()
        data=np.fromfile(src,dtype='<f4')
        self.tag=data[:1].copy()
        assert self.tag[0]==np.float32(20261224)
        shapes=[(64,),(64,32),(32,),(32,32),(32,),(4,32),(4,)]
        height,rem=divmod(data.size-1-sum(map(math.prod,shapes)),64)
        assert rem==0 and height==3096,(rem,height)
        self.height=height
        start=1
        for key,shape in zip(('emb','b0','w1','b1','w2','b2','w3','b3'),[(height,64),*shapes]):
            end=start+math.prod(shape)
            setattr(self,key,nn.Parameter(torch.from_numpy(data[start:end].reshape(shape).copy())))
            start=end

    def forward(self,x):
        z=x@self.emb
        h=F.relu(F.relu(z+self.b0)@self.w1+self.b1)
        k=F.relu(h@self.w2+self.b2)
        return F.linear(k,self.w3[:3],self.b3[:3])

    def write(self,path):
        with open(path,'xb') as f:
            self.tag.tofile(f)
            for p in self.parameters():
                p.detach().cpu().numpy().astype('<f4',copy=False).tofile(f)


class Data:
    def __init__(self,folder,model,device):
        indices=np.fromfile(folder/'pairs.dat',dtype=[('game','<u4'),('left','<u2'),('remain','<u2'),
                                                     ('n','<u2'),('side','<u2')])
        ids=np.fromfile(folder/'rows.dat',dtype='<i2')
        assert len(indices)>0 and len(indices)%2==0
        assert np.all(indices['side'].reshape(-1,2)==[0,1])
        for key in ('left','game'):
            assert np.all(indices[key][::2]==indices[key][1::2])
        assert (indices['remain']<indices['left']).all()
        size=indices['n'].astype(np.int64)
        assert size.sum()==len(ids) and ids.min()>=0 and ids.max()<model.height
        def array(x):
            return torch.tensor(x.copy(),device=device)
        self.width=int(size.max())
        self.ids=array(ids)
        self.count=array(size.astype(np.int32))
        self.starts=array(size.cumsum()-size)
        self.columns=torch.arange(self.width,device=device,dtype=torch.int32)
        self.sides=torch.arange(2,device=device)
        self.height=model.height
        valid=indices['game'][::2]%20==0
        self.test=array(np.where(valid)[0])
        self.train=array(np.where(~valid)[0])
        steps=array(indices['left'].astype(np.float32)-indices['remain'].astype(np.float32))
        won=array((indices['remain']==0).astype(np.float32))
        smooth=1-(1-won)*torch.exp(-.0135*(steps-1))
        gain=won+(1-won)*.55*(1-torch.exp(-.017*steps))
        self.y=torch.stack([5*gain,smooth,won],1).view(-1,2,3)
        self.device=device
        print(f'{len(ids):,} sparse inputs, {len(self.train):,} train pairs, {len(self.test):,} validation pairs',flush=True)

    def batch(self,i):
        a=(2*i[:,None]+self.sides).flatten()
        col=self.columns[None,:]
        mask=col<self.count[a,None]
        idx=self.starts[a,None]+torch.where(mask,col,0)
        features=torch.zeros(len(a),self.height,device=self.device)
        features.scatter_add_(1,self.ids[idx].long(),mask.float())
        return features,self.y[i]


def losses(output,y):
    z=output.view(-1,2,3)
    a=(z[:,0,0]-z[:,1,0])-(y[:,0,0]-y[:,1,0])
    b=F.binary_cross_entropy_with_logits(z[:,:,1:],y[:,:,1:],reduction='none')
    return torch.stack([a.square().mean(),b[:,:,0].mean(),b[:,:,1].mean()])


@torch.no_grad()
def test(net,data,batch):
    report=torch.zeros(6,device=data.device)
    for i in data.test.split(batch):
        x,y=data.batch(i)
        pred=net(x)
        score=pred.view(-1,2,3)
        pick=score[:,0,0]>=score[:,1,0]
        choice=torch.where(pick[:,None],y[:,0,:],y[:,1,:])
        report[:3]+=losses(pred,y)*len(i)
        report[3:]+=choice.sum(0)
    return [round(k,7) for k in (report/len(data.test)).tolist()]


def main(a):
    begin=time.monotonic()
    torch.manual_seed(a.seed)
    torch.set_num_threads(2)
    dev=torch.device(a.device)
    if dev.type=='cuda':
        print(torch.__version__,torch.cuda.get_device_name(),flush=True)
        torch.backends.cuda.matmul.allow_tf32=True
    a.out.mkdir(parents=True,exist_ok=False)
    n=Net(a.net).to(dev)
    data=Data(a.data,n,dev)
    opt=torch.optim.AdamW(n.parameters(),lr=a.lr,weight_decay=.005,fused=dev.type=='cuda')
    weights=torch.tensor([a.pair,1.,.65],device=dev)
    history=[]
    for epoch in range(a.epochs+1):
        if epoch:
            perm=torch.randperm(len(data.train),device=dev)
            for j,i in enumerate(data.train[perm].split(a.batch)):
                x,y=data.batch(i)
                loss=losses(n(x),y)
                progress=(epoch-1+j*a.batch/len(data.train))/a.epochs
                opt.param_groups[0]['lr']=a.lr*(.1+.9*(1+math.cos(math.pi*progress))/2)
                opt.zero_grad(set_to_none=True)
                (loss@weights).backward()
                torch.nn.utils.clip_grad_norm_(n.parameters(),2.)
                opt.step()
        score=test(n,data,a.batch)
        path=a.out/f'epoch-{epoch}.bin'
        n.write(path)
        assert all(math.isfinite(x) for x in score)
        result=dict(epoch=epoch,scores=score,seconds=round(time.monotonic()-begin,2),
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        history.append(result)
        print(result,flush=True)
        (a.out/'train.json').write_text(json.dumps(dict(args=vars(a),torch=torch.__version__,
                                            history=history),default=str,indent=2)+'\n')


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('data',type=Path)
    cli.add_argument('out',type=Path)
    cli.add_argument('--net',type=Path,default=Path('solver/blind.bin'))
    cli.add_argument('--batch',type=int,default=2048)
    cli.add_argument('--seed',type=int,default=516094)
    cli.add_argument('--device',default='cuda')
    cli.add_argument('--lr',type=float,default=.00015)
    cli.add_argument('--pair',type=float,default=.6)
    cli.add_argument('--epochs',type=int,default=8)
    main(cli.parse_args())
