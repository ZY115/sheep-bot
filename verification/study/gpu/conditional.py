"""Learn a conditional face probability at the frontier, given only earlier
faces and a hypothesized layout. Keep unknown suits exchangeable. All examples
are synthetic. Prediction and policy tests use disjoint game seeds.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from cuda import HERE, Kernel

K,D=20,64

class Dataset:
    def __init__(self,source):
        def mapping(s,n):
            data=np.memmap(str(source)+s,dtype='<i4',mode='c').reshape(-1,n)
            return torch.from_numpy(data).cuda()
        self.decks=mapping('.maps',290)
        self.samples=mapping('.obs',11)
        d=self.decks
        m=self.samples
        assert 0<d[:,0].min() and d[:,0].max()<=288 and d[:,1].max()<K
        assert m[0,0]==0 and m[-1,0]==len(d)-1
        for part in m.split(1<<20):
            assert not ((part[:,0]<0)|(part[:,0]>=len(d))).any()
            assert not ((part[:,1]<0)|(part[:,1]>=d[part[:,0],0])).any()
            bits=part.gather(1,((part[:,1]>>5)+2).long()[:,None])[:,0]
            assert not ((bits>>(part[:,1]&31))&1).any()
        print(source,len(d),'decks',len(m),'conditions',flush=True)
    def batch(self,op,ids):
        n=len(ids)
        x=torch.empty((n,K,D),device='cuda')
        y=torch.empty(n,device='cuda',dtype=torch.int32)
        m=torch.empty(n,4,device='cuda',dtype=torch.int32)
        assert ids.dtype==torch.int32 and ids.is_contiguous()
        op.launch(n,288,self.decks,self.samples,ids,x,y,m)
        return x,y.long(),m

def encode():
    return Kernel((HERE/'conditional.h').read_bytes()+b'\n'+(HERE/'conditional.cu').read_bytes(),b'encode')

class Density(nn.Module):
    def __init__(self):
        super().__init__()
        self.local=nn.Sequential(nn.Linear(D,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU())
        self.shared=nn.Linear(64,32)
        self.choice=nn.Sequential(nn.Linear(32,32),nn.ReLU(),nn.Linear(32,1))
        self.register_buffer('index',torch.arange(K)[None],persistent=False)
    def forward(self,x,m):
        # All absent suits have exactly the same features. Their combined
        # event is represented by a single category with a multiplicity term.
        z=self.local(x)
        known=m[:,1,None]
        n=m[:,0,None]
        active=z*(self.index<n).unsqueeze(2)
        pool=torch.cat((active.sum(1)*.0625,active.amax(1)),1)
        gate=self.shared(pool)
        out=self.choice[0](z)+gate[:,None]
        raw=self.choice[2](F.relu(out)).squeeze(2).float()
        extra=(n-known).float().clamp(min=.2).log()
        return (raw+(self.index==known)*extra).masked_fill(self.index>known,-1.e7)

def export(net,path):
    with path.open('xb') as f:
        f.write(b'FD01')
        for layer in (net.local[0],net.local[2],net.shared,net.choice[0],net.choice[2]):
            for field in (layer.weight.T,layer.bias):
                w=field.detach().cpu().numpy()
                assert np.isfinite(w).all()
                np.ascontiguousarray(w,dtype='<f4').tofile(f)
    return hashlib.sha256(path.read_bytes()).hexdigest()

@torch.no_grad()
def score(net,samples,op,b):
    result=torch.zeros(4,device='cuda',dtype=torch.float64)
    for ids in torch.arange(len(samples.samples),device='cuda',dtype=torch.int32).split(b):
        x,y,m=samples.batch(op,ids)
        z=net(x,m)
        p=z.softmax(-1)
        result+=torch.stack((F.cross_entropy(z,y,reduction='sum'),
           (z.argmax(1)==y).sum(),(p.square().sum(1)+1-2*p.gather(1,y[:,None])[:,0]).sum(),
           (y==m[:,1]).sum()))
    return [round(v,7) for v in (result/len(samples.samples)).tolist()]

def main(a):
    start=time.monotonic()
    torch.manual_seed(a.seed)
    torch.set_num_threads(2)
    train=Dataset(a.train)
    test=Dataset(a.test)
    op=encode()
    net=Density().cuda()
    if a.init:net.load_state_dict(torch.load(a.init,weights_only=True,map_location='cuda'))
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.001,fused=True)
    history=[]
    a.out.mkdir(parents=True,exist_ok=False)
    info=dict(args=vars(a),version=torch.__version__,gpu=torch.cuda.get_device_name(),history=history,
              samples=len(train.samples),held=len(test.samples),fields=['nll','accuracy','brier','unknown'])
    for epoch in range(a.epochs+1):
        if epoch:
            total=torch.zeros(1,device='cuda')
            for batch,ids in enumerate(torch.randperm(len(train.samples),device='cuda',dtype=torch.int32).split(a.batch)):
                p=(epoch-1+batch*a.batch/len(train.samples))/a.epochs
                opt.param_groups[0]['lr']=a.lr*(.06+.94*math.cos(p*math.pi*.5))
                x,y,m=train.batch(op,ids)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    z=net(x,m)
                loss=F.cross_entropy(z,y)
                total+=len(ids)*loss.detach()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),2)
                opt.step()
                if batch%500==499:print('batch',epoch,batch+1,round(total.item()/((batch+1)*a.batch),5),flush=True)
        metrics=score(net,test,op,a.batch)
        assert all(math.isfinite(v) for v in metrics)
        digest=export(net,a.out/f'face-{epoch}.bin')
        torch.save(net.state_dict(),a.out/f'face-{epoch}.pt')
        record=dict(epoch=epoch,metrics=metrics,seconds=round(time.monotonic()-start,2),sha=digest)
        history.append(record)
        (a.out/'report.json').write_text(json.dumps(info,default=str,indent=2)+'\n')
        print('validation',record,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--train',type=Path,default=Path('out/study/face-train'))
    p.add_argument('--test',type=Path,default=Path('out/study/face-test'))
    p.add_argument('--init',type=Path)
    p.add_argument('--seed',type=int,default=1423209)
    p.add_argument('--epochs',type=int,default=10)
    p.add_argument('--batch',type=int,default=8192)
    p.add_argument('--lr',type=float,default=.003)
    main(p.parse_args())
