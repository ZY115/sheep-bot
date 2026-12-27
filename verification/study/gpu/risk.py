"""Learn which equally viable public choices have stronger hidden continuations.

Each label is an exact short-horizon upper bound in a synthetic world. It is
never an empirical win or a claim that the hidden continuation can be played.
Only a partial observation, legal score and visible proof reach the model.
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

class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.input=nn.Linear(256,64)
        self.context=nn.Linear(128,64,bias=False)
        self.mid=nn.Linear(64,64)
        self.hidden=nn.Linear(64,64)
        self.final=nn.Linear(64,5)

    def forward(self,x,mask):
        code=F.silu(self.input(x))
        masked=code*mask[:,:,None]
        ctx=torch.cat((masked.sum(1)*.0625,masked.amax(1).clamp_min(0)),1)
        mid=F.silu(self.mid(code)+self.context(ctx)[:,None])
        return self.final(F.silu(self.hidden(mid))).float()

def export(net,dest):
    with dest.open('xb') as f:
        f.write(b'RK01')
        for layer in (net.input,net.context,net.mid,net.hidden,net.final):
            for par in (layer.weight.T,layer.bias):
                if par is not None:
                    a=par.detach().cpu().numpy()
                    if not np.isfinite(a).all():raise ValueError('unstable model')
                    np.ascontiguousarray(a,dtype='<f4').tofile(f)
    return hashlib.sha256(dest.read_bytes()).hexdigest()

class Set:
    def __init__(self,path):
        self.pos=np.memmap(str(path)+'.positions',mode='r',dtype='<i4').reshape(-1,5)
        self.data=np.memmap(str(path)+'.choices',mode='c',dtype='<i2').reshape(-1,258)
        self.sizes=self.pos[:,2].astype('int64')
        assert self.sizes.min()>=2 and self.sizes.max()<=64
        self.starts=self.sizes.cumsum()-self.sizes
        assert self.sizes.sum()==len(self.data)
        assert (self.pos[:,4]>=0).all() and (self.pos[:,4]<self.sizes).all()
        self.n=len(self.sizes)
        known=self.data[:,0].astype('int32')//8
        label=self.data[:,1].astype('int32')//8
        assert known.min()>=0 and known.max()<=2 and label.min()>=0 and label.max()<=4
        assert np.array_equal(known[self.starts+self.pos[:,4]],self.pos[:,3])
        same=known==self.pos[:,3].repeat(self.sizes)
        assert np.add.reduceat(same.astype('int32'),self.starts).min()>=2
        hi=np.maximum.reduceat(np.where(same,label,-1),self.starts)
        lo=np.minimum.reduceat(np.where(same,label,99),self.starts)
        self.info=dict(data=str(path),states=self.n,options=len(known),boards=len(np.unique(self.pos[:,0])),
                       distinguishable=int((hi!=lo).sum()),regret=int((hi>label[self.starts+self.pos[:,4]]).sum()),
                       optimistic=int((known>label).sum()),
                       positions_sha=hashlib.sha256(self.pos).hexdigest(),
                       choices_sha=hashlib.sha256(self.data).hexdigest())

    def batches(self,batch,random=None):
        pack=16*batch
        blocks=np.arange(0,self.n,pack)
        if random is not None:random.shuffle(blocks)
        for start in blocks:
            end=min(start+pack,self.n)
            offset=self.starts[start]
            sizes=self.sizes[start:end]
            data=torch.as_tensor(self.data[offset:offset+sizes.sum()],device='cuda')
            positions=torch.tensor(self.pos[start:end],device='cuda')
            first=torch.tensor(self.starts[start:end]-offset,device='cuda')
            order=torch.arange(end-start,device='cuda')
            if random is not None:order=order[torch.randperm(end-start,device='cuda')]
            columns=torch.arange(int(sizes.max()),device='cuda')
            for i in order.split(batch):
                mask=columns[None]<positions[i,2,None]
                idx=torch.where(mask,first[i,None]+columns,0)
                row=data[idx]
                x=row[:,:,2:].view(torch.float16).float().masked_fill_(~mask[:,:,None],0)
                yield x,mask,row[:,:,0].long()//8,row[:,:,1].long()//8,positions[i,3].long(),positions[i,4].long()

def labels(sample):
    x,mask,visible,actual,level,best=sample
    tie=mask&(visible==level[:,None])
    steps=torch.arange(1,5,device=x.device)
    reached=(actual[:,:,None]>=steps).float()
    weight=(steps>level[:,None]).float()
    weight*=.68**(steps-level[:,None]-1).float()
    # Include failures of optimistic visible assumptions in the target.
    weight+=.5*(steps<=level[:,None]).float()
    score=(reached*weight[:,None]).sum(2)
    return tie,reached,score,weight

def center(x,mask):
    return x-(x*mask).sum(1,keepdim=True)/mask.sum(1,keepdim=True).clamp(min=1)

def step(net,sample,scale):
    x,mask,visible,actual,level,best=sample
    tie,reached,score,weight=labels(sample)
    alpha=tie.float()/tie.sum(1,keepdim=True)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        logits=net(x,mask)
    crit=F.binary_cross_entropy_with_logits(logits[:,:,:4],reached,reduction='none')
    risk=(crit*weight[:,None]).sum(2)/(weight.sum(1,keepdim=True)+1.e-5)
    excess=logits[:,:,4]
    gap=center(excess-score,tie)
    # The same board may be easy or impossible no matter what is played.
    # Fit differences on the *same* observation in addition to marginals.
    return ((gap.square()+scale*risk)*alpha).sum(1).mean()

@torch.no_grad()
def validate(net,cases,batch):
    sizes=(0.,5.,15.,45.,150.)
    totals=torch.zeros(2,len(sizes),4,device='cuda',dtype=torch.float64)
    for s in cases.batches(batch):
        x,mask,visible,actual,level,best=s
        tie,reached,score,weight=labels(s)
        z=net(x,mask)
        pred=(torch.sigmoid(z[:,:,:4])*weight[:,None]).sum(2)
        high=actual.masked_fill(~tie,-1).amax(1)
        for mode,a in enumerate([pred,z[:,:,4]]):
            for k,c in enumerate(sizes):
                chosen=(x[:,:,233]*5+c*a).masked_fill(~tie,-1.e6).argmax(1) if c else best
                h=actual.gather(1,chosen[:,None]).flatten()
                g=score.gather(1,chosen[:,None]).flatten()
                totals[mode,k]+=torch.stack((g.sum(),h.sum(),(h<high).sum(),(chosen!=best).sum()))
    return {f'{name}@{int(c)}':dict(score=round(s/cases.n,6),triples=int(h),regret=int(b),changes=int(d))
            for name,rows in zip(['reach','contrast'],totals.tolist())
            for c,(s,h,b,d) in zip(sizes,rows)}

def main(args):
    if args.train.resolve()==args.test.resolve():raise ValueError('Require separate data')
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=True
    random=np.random.default_rng(args.seed)
    train=Set(args.train);test=Set(args.test)
    args.out.mkdir(exist_ok=False,parents=True)
    config=dict(args=vars(args),train=train.info,test=test.info,torch=torch.__version__,
                hardware=torch.cuda.get_device_name())
    print(config,flush=True)
    (args.out/'args.json').write_text(json.dumps(config,indent=2,default=str))
    net=Policy().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=args.lr,eps=1.e-5,weight_decay=.001,fused=True)
    report=[]
    t0=time.monotonic()
    for epoch in range(1,args.epochs+1):
        opt.param_groups[0]['lr']=args.lr*(.08+.92*math.cos(.5*math.pi*(epoch-1)/args.epochs))
        total=torch.zeros((),device='cuda')
        for sample in train.batches(args.batch,random):
            loss=step(net,sample,args.scale)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            total+=loss.detach()*len(sample[0])
        loss=(total/train.n).item()
        if not math.isfinite(loss):raise RuntimeError('nonfinite loss')
        scores=validate(net,test,args.batch)
        path=args.out/f'risk-{epoch}.pt'
        torch.save(net.state_dict(),path)
        digest=export(net,path.with_suffix('.bin'))
        report.append(dict(epoch=epoch,loss=loss,scores=scores,seconds=time.monotonic()-t0,sha=digest))
        print(epoch,round(loss,6),scores['reach@0'],scores['reach@45'],scores['contrast@45'],
              round(time.monotonic()-t0,1),flush=True)
        (args.out/'report.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('out','train','test'):p.add_argument(name,type=Path)
    p.add_argument('--lr',type=float,default=.0018)
    p.add_argument('--epochs',type=int,default=16)
    p.add_argument('--scale',type=float,default=.5)
    p.add_argument('--seed',type=int,default=11108227)
    p.add_argument('--batch',type=int,default=1024)
    main(p.parse_args())
