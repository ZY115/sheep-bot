"""Learn actionwise survival probabilities from proven intervals only.

The inputs are frozen before inspecting the full layout. Each row is scored
by shared parameters with invariant context pooling over the other options.
The final blind continuation on the check set is used for reporting only.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import hashlib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

WIDTH=6
DIM=384
TARGETS=(1,2,3,6,9,12,18,120)


def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


class Examples:
    def __init__(self,folder,limit=None):
        self.folder=folder
        with (folder/'games.csv').open() as f:
            rows=csv.DictReader(f)
            table=[(int(r['case']),int(r['kept']),int(r['n']),int(r['steps'])) for r in rows]
        if limit:
            assert len(table)>=limit
            table=table[:limit]
        n=sum(r[1] for r in table)
        self.gamecount=len(table)
        assert list(range(len(table)))==[r[0] for r in table]
        self.n=n
        d=np.fromfile(folder/'rows','<i4',count=n*35).reshape(n,35)
        self.x=np.memmap(folder/'columns','<f2','c',shape=(n,WIDTH,DIM))
        ids=d[:,0].copy()
        assert np.array_equal(np.bincount(ids,minlength=len(table)),[r[1] for r in table])
        assert (np.diff(ids)>=0).all()
        assert (d[:,2]==np.asarray(table)[ids,2]).all()
        assert np.all(d[:,1]-d[:,6]==3*d[:,7])
        self.valid=np.arange(WIDTH)[None,:]<d[:,5,None]
        assert np.array_equal(np.minimum(WIDTH,d[:,3]),d[:,5])
        assert np.all(self.x[:,0,377]==1)
        active=(self.x[:,:,380]>0)|(self.x[:,:,381]!=0)
        assert np.array_equal(active,self.valid)
        labels=d[:,11:].reshape(n,WIDTH,4)
        lo,hi,seen,blind=[labels[:,:,k] for k in range(4)]
        remain=d[:,2]//3-d[:,7]
        assert (lo<=hi).all() and (lo>=seen).all() and (lo>=blind).all()
        assert (hi<=remain[:,None]).all()
        assert (blind[:,0]==np.asarray(table)[ids,3]//3-d[:,7]-2*(np.asarray(table)[ids,3]!=d[:,2])).all()
        targets=np.minimum(np.asarray(TARGETS)[None,:],remain[:,None])
        yes=lo[:,:,None]>=targets[:,None,:]
        no=hi[:,:,None]<targets[:,None,:]
        self.truth=np.where(self.valid[:,:,None]&(yes|no),yes.astype('i1'),-1).astype('i1')
        self.clock=d[:,1]
        self.urgent=d[:,10]>0
        self.slot=d[:,6]
        self.games=ids
        self.blind=np.where(self.valid&(blind>=0),(blind==remain[:,None]).astype('i1'),-1)
        self.meta=dict(folder=folder.as_posix(),config=json.loads((folder/'params.json').read_text()),
                    games=self.gamecount,observations=n,options=int(self.valid.sum()),
                    urgent=int(self.urgent.sum()),columns=hashlib.sha256(self.x).hexdigest(),
                    labels=hashlib.sha256(d).hexdigest(),known=(self.truth>=0).sum((0,1)).tolist(),
                    gain_sites=((self.truth==1)&(self.truth[:,0,None,:]==0)).any(1).sum(0).tolist())

    def batches(self,size,gen=None):
        blocks=list(range(0,self.n,size*12))
        if gen is not None:gen.shuffle(blocks)
        for start in blocks:
            block=np.arange(start,min(self.n,start+12*size))
            if gen is not None:gen.shuffle(block)
            for i in range(0,len(block),size):
                idx=block[i:i+size]
                yield tuple(torch.from_numpy(d[idx]).cuda(non_blocking=True)
                            for d in (self.x,self.valid,self.truth,self.urgent))


class Risk(nn.Module):
    def __init__(self):
        super().__init__()
        self.local=nn.Linear(DIM,64)
        self.fuse=nn.Linear(192,64)
        self.refine=nn.Linear(64,64)
        self.out=nn.Linear(64,len(TARGETS))

    def forward(self,x,mask):
        a=F.silu(self.local(x.float().clamp(-8,8)))
        m=mask[:,:,None]
        mean=(a*m).sum(1,keepdim=True)/m.sum(1,keepdim=True)
        best=a.masked_fill(~m,-10000).amax(1,keepdim=True)
        z=F.silu(self.fuse(torch.cat((a,mean.expand_as(a),best.expand_as(a)),2)))
        return self.out(F.silu(self.refine(z))).float()

    def save(self,file):
        with file.open('xb') as f:
            f.write(b'EX01')
            for h in (self.local,self.fuse,self.refine,self.out):
                for w in (h.weight.T,h.bias):
                    a=np.ascontiguousarray(w.detach().cpu().numpy(),'<f4')
                    assert np.isfinite(a).all()
                    a.tofile(f)
        return digest(file)


def objective(net,batch,a):
    x,mask,y,urgent=batch
    with torch.autocast('cuda',dtype=torch.bfloat16):
        z=net(x,mask)
    # Estimate absolute risk and conditional preference. Inconclusive
    # intervals contribute nothing in either term. No assumption that
    # survival for 18 groups implies a full solution.
    key=(y>=0)
    w=(1.+urgent.float()[:,None,None]*(a.alert-1.))
    truth=(y==1)
    base=F.binary_cross_entropy_with_logits(z,truth.float(),reduction='none')
    scale=key*w
    risk=(base*scale).sum((0,1))/scale.sum((0,1)).clamp_min(1)
    if a.order:
        # Compare each provably better action with each provably worse one.
        # Average over actions at a site, avoiding duplicate weighting
        # for several interchangeable alternatives.
        pairs=truth[:,:,None,:]&(y[:,None,:,:]==0)
        loss=F.softplus(z[:,None,:,:]-z[:,:,None,:])
        count=pairs.sum((1,2))
        weight=w[:,0]*(count>0)
        relative=(pairs*loss).sum((1,2))/count.clamp_min(1)
        risk=risk+a.order*(relative*weight).sum(0)/weight.sum(0).clamp_min(1)
    return (risk.mean()+a.end*risk[-1])/(1.+a.end)


def merit(pred):
    s=pred.sigmoid()
    return torch.stack((s.mean(-1),s[:,:,:3].mean(-1),s[:,:,3:6].mean(-1),
                       s[:,:,5:].mean(-1),s[:,:,-1],s[:,:,2],s[:,:,4]),dim=-1)


def summarize(data,delta,upto=6,guard=0,cuts=(0.,.01,.03,.07,.15)):
    ok=data.valid.copy()
    if guard&1:ok&=data.urgent[:,None]
    if guard&2:
        protected=np.round(data.x[:,:,224:227]).sum(-1)
        ok&=protected>=protected[:,0,None]
    if guard&4:
        ok&=(data.x[:,:,320]==0)|(data.x[:,:,334]>=data.x[:,0,None,334])
    if guard&8:
        ok&=data.slot[:,None]>=4
    ok[:,upto:]=False
    ok[:,0]=False
    ok&=data.blind>=0 if np.any(data.blind[:,1:]>=0) else True
    rank=np.where(ok[:,:,None],delta,-1.e6)
    best=np.argmax(rank,axis=1)
    value=rank.max(axis=1)
    row=np.arange(data.n)[:,None]
    selected=data.truth[row,best,:]
    anchor=data.truth[:,0,None,:]
    actual=data.blind[row,best]-data.blind[:,0,None]
    measured=bool(np.any(data.blind[:,1:]>=0))
    summary={}
    for cut in cuts:
        act=value>cut
        more=((selected==1)&(anchor==0)&act[:,:,None]).sum(0)
        less=((selected==0)&(anchor==1)&act[:,:,None]).sum(0)
        for k in range(act.shape[1]):
            m=act[:,k]
            r=dict(changed=int(m.sum()),up=more[k].tolist(),down=less[k].tolist())
            if measured:
                returns=actual[:,k]*m
                net=np.bincount(data.games,weights=returns,minlength=data.gamecount)
                r.update(gain=int((returns>0).sum()),loss=int((returns<0).sum()),net=int(net.sum()),
                         grouped95=round(1.96*math.sqrt(data.gamecount)*np.std(net,ddof=1),1))
            summary[f'm{k}g{guard}w{upto}c{round(cut*1000)}']=r
    return summary


@torch.no_grad()
def assess(net,data,size):
    net.eval()
    score=torch.cat([net(x,mask).cpu() for x,mask,*_ in data.batches(size)])
    assert torch.isfinite(score).all()
    y=torch.from_numpy(data.truth)
    errors=F.binary_cross_entropy_with_logits(score,(y==1).float(),reduction='none')
    loss=((errors*(y>=0)).sum((0,1))/(y>=0).sum((0,1)).clamp_min(1)).numpy()
    s=merit(score).numpy()
    delta=s-s[:,0,None,:]
    result={}
    for mask in [0,3]:
        result.update(summarize(data,delta,guard=mask))
    return loss, result


def main(a):
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32=True
    gen=np.random.default_rng(a.seed)
    train=Examples(a.train,a.limit)
    valid=Examples(a.valid,a.check)
    def region(d):
        v=d.meta['config']
        return range(v['seed'],v['seed']+v['games'])
    left,right=region(train),region(valid)
    assert left.stop<=right.start or right.stop<=left.start
    net=Risk().cuda()
    if a.init:net.load_state_dict(torch.load(a.init,weights_only=True))
    if a.no_rank:
        with torch.no_grad():net.local.weight[:,376:].zero_()
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.01,eps=1.e-5,fused=True)
    a.out.mkdir(exist_ok=False)
    meta=dict(args=vars(a),train=train.meta,validation=valid.meta,torch=torch.__version__,
              model=torch.cuda.get_device_name(),targets=TARGETS)
    (a.out/'args.json').write_text(json.dumps(meta,indent=2,default=str)+'\n')
    print('train',train.n,'valid',valid.n,meta['train']['gain_sites'],flush=True)
    report=[]
    for epoch in range(1,a.epochs+1):
        opt.param_groups[0]['lr']=a.lr*(.2+.8*math.cos(math.pi*.5*(epoch-1)/a.epochs))
        net.train()
        total=torch.zeros((),device='cuda')
        batches=0
        for batch in train.batches(a.batch,gen):
            if a.no_rank:batch[0][:,:,376:]=0
            loss=objective(net,batch,a)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            total+=loss.detach()
            batches+=1
        metric,summary=assess(net,valid,a.batch)
        prefix=a.out/f'risk-{epoch}'
        torch.save(net.state_dict(),prefix.with_suffix('.pt'))
        code=net.save(prefix.with_suffix('.bin'))
        report.append(dict(epoch=epoch,fit=float(total/batches),logloss=metric.tolist(),
                           sha256=code,scores=summary))
        (a.out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        print(epoch,round(float(metric.mean()),5),summary['m0g3w6c30'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--train',type=Path,default=Path('out/study/crisis-train'))
    p.add_argument('--valid',type=Path,default=Path('out/study/crisis-dev'))
    p.add_argument('--limit',type=int)
    p.add_argument('--check',type=int)
    p.add_argument('--epochs',type=int,default=9)
    p.add_argument('--batch',type=int,default=2048)
    p.add_argument('--seed',type=int,default=133274029)
    p.add_argument('--lr',type=float,default=.00125)
    p.add_argument('--alert',type=float,default=2.)
    p.add_argument('--order',type=float,default=.35)
    p.add_argument('--end',type=float,default=.4)
    p.add_argument('--no-rank',action='store_true')
    p.add_argument('--init',type=Path)
    main(p.parse_args())
