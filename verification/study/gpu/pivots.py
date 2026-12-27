"""Learn which of two public experts to follow in a disagreement.

Each candidate is clicked once, then evaluated under the SAME fixed policy
to a terminal outcome. All rankings and 256 features per proposed move are
committed before the continuations run. The terminal results, board lengths
and ids below are available to the loss and the evaluation script only.
"""
import argparse
from pathlib import Path
import hashlib
import json
import csv
import math
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


class Trials:
    def __init__(self,base,limit=None):
        raw=json.loads((base/'params.json').read_text())
        self.num=limit or raw['games']
        assert 1<=self.num<=raw['games']
        with (base/'cases.csv').open() as f:
            reader=csv.DictReader(f)
            g=np.array([[int(r[k]) for k in ('case','n','win','steps','sites','alternatives','merged','mixed','changed')]
                        for _,r in zip(range(self.num),reader)],int)
        assert len(g)==self.num and np.array_equal(g[:,0],np.arange(self.num))
        n=self.n=int(g[:,4].sum())
        self.x=np.memmap(base/'columns',mode='c',dtype='<f2',shape=(n,3,256))
        d=np.fromfile(base/'outcomes','<i4',count=n*16).reshape(n,16)
        self.id=d[:,0]
        assert np.array_equal(np.bincount(self.id,minlength=len(g)),g[:,4])
        assert np.all(self.id[1:]>=self.id[:-1])
        self.steps,self.slot=d[:,1],d[:,3]
        assert np.all(self.steps==d[:,6]*3+self.slot)
        assert d[:,4].min()==2 and d[:,4].max()==3
        self.mask=np.arange(3)[None,:]<d[:,4,None]
        assert int(self.mask.sum())==n+g[:,5].sum()
        assert np.all(self.x[:,:,227:230].sum(axis=1)==1)
        assert np.all(self.x[:,0,229]==1) and np.all(self.x[:,1:,229]==0)
        assert not np.any(self.x[~self.mask])
        assert np.array_equal(d[:,7],g[self.id,3])
        assert np.array_equal(d[:,7]==g[self.id,1],g[self.id,2].astype(bool))
        assert not np.any(d[:,7:10][~self.mask])
        assert np.all((d[:,7:10]>d[:,1,None])==self.mask)
        self.steps_left=g[self.id,1,None]-d[:,7:10]
        assert self.steps_left.min()>=0
        self.won=self.steps_left==0
        assert np.all((d[:,7:10]==3*d[:,10:13]+6*(~self.won))|~self.mask)
        self.ranked=d[:,10:13]-d[:,6,None]
        assert np.all(self.ranked[self.mask]>=0)
        self.changes=((self.won!=self.won[:,0,None])&self.mask).any(1)
        assert np.array_equal(np.bincount(self.id[self.changes],minlength=len(g)),g[:,7])
        diff=((self.ranked!=self.ranked[:,0,None])&self.mask).any(1)
        assert np.all(diff|~self.changes)
        joined=d[:,13:]>=0
        assert not np.any(joined&self.mask&(d[:,7:10]!=d[:,7,None]))
        assert int((joined&self.mask).sum())==g[:,6].sum()
        # Keep every informative pair. Equal terminal returns have zero
        # pairwise objective. No setup or sampling weights reach the player.
        self.record=np.flatnonzero(diff)
        self.meta=dict(name=base.name,configuration=raw,games=self.num,wins=int(g[:,2].sum()),
                  states=n,three=int((d[:,4]==3).sum()),trials=int(g[:,5].sum()),
                  different=int(self.changes.sum()),informative=len(self.record),
                  salvage=int(g[g[:,2]==0,8].sum()),harm=int(g[g[:,2]==1,8].sum()),
                  merged=int(g[:,6].sum()),columns=hashlib.sha256(self.x).hexdigest(),
                  outcomes=hashlib.sha256(d).hexdigest())
        if self.num==raw['games']:
            assert (base/'columns').stat().st_size==n*3*256*2
            assert (base/'outcomes').stat().st_size==n*16*4

    def batches(self,size,gen=None,device='cuda'):
        if gen is None:ids=np.arange(self.n)
        else:ids=gen.permutation(self.record)
        for k in range(0,len(ids),size):
            pick=ids[k:k+size]
            yield tuple(torch.from_numpy(d[pick]).to(device,non_blocking=True)
                    for d in (self.x,self.mask,self.ranked,self.won))


class Rule(nn.Module):
    def __init__(self,dropout=.1):
        super().__init__()
        self.local=nn.Linear(256,64)
        self.compare=nn.Linear(192,64)
        self.correct=nn.Linear(64,64)
        self.read=nn.Linear(64,4)
        self.drop=nn.Dropout(dropout)

    def forward(self,x,m):
        v=F.silu(self.local(x.float().clamp(-8.,8.)))
        use=m[:,:,None]
        pooled=(v*use).sum(1,keepdim=True)/use.sum(1,keepdim=True)
        wide=v.masked_fill(~use,-1.e4).amax(1,keepdim=True)
        ctx=torch.cat([v,pooled.expand_as(v),wide.expand_as(v)],dim=2)
        c=F.silu(self.compare(self.drop(ctx)))
        return self.read(F.silu(self.correct(self.drop(c)))).float()

    def save(self,dst):
        with dst.open('xb') as f:
            f.write(b'PV01')
            for l in [self.local,self.compare,self.correct,self.read]:
                for w in [l.weight.T,l.bias]:
                    a=np.ascontiguousarray(w.detach().cpu().numpy(),'<f4')
                    assert np.isfinite(a).all()
                    a.tofile(f)
        return digest(dst)


def objective(net,batch,aux,head):
    x,m,groups,won=batch
    s=net(x,m)
    legal=m[:,:,None]&m[:,None,:]
    wins=won[:,:,None]&~won[:,None,:]
    gap=groups[:,:,None]-groups[:,None,:]
    lead=(gap>0)
    # The second and third objectives exploit relative progress even in
    # two losing branches. The first only sees discordant win outcomes.
    order=torch.stack((wins,lead,lead&(wins|(gap>=4)),lead&(wins|(gap>=12))),-1)
    active=order&legal[:,:,:,None]
    if head:
        anchor=torch.arange(3,device=x.device)==0
        active=active&(anchor[None,:,None,None]|anchor[None,None,:,None])
    gaps=s[:,:,None,:]-s[:,None,:,:]
    weights=active.float()/active.sum((1,2),keepdim=True).clamp_min(1)
    sums=(weights*F.softplus(-gaps)).sum((0,1,2))
    each=sums/weights.sum((0,1,2)).clamp_min(1)
    return (each[0]+aux*each[1:].mean())/(1+aux)


def compare(d,chosen):
    assert d.mask[np.arange(d.n),chosen].all()
    diff=d.won[np.arange(d.n),chosen].astype(int)-d.won[:,0]
    cluster=np.bincount(d.id,weights=diff,minlength=d.num)
    plus,minus=diff>0,diff<0
    switched=chosen!=0
    # One-site effects along the reference trajectory. Also estimate the
    # policy that can intervene only ONCE, at its first trigger per game.
    first=np.flatnonzero(switched)
    first=first[np.unique(d.id[first],return_index=True)[1]]
    return dict(changes=int(switched.sum()),gain=int(plus.sum()),loss=int(minus.sum()),net=int(diff.sum()),
          margin95=round(float(np.std(cluster,ddof=1)*math.sqrt(d.num)*1.96),2),
          games=len(first),first_gain=int(plus[first].sum()),first_loss=int(minus[first].sum()),
          first_net=int(diff[first].sum()))


def rank(z):
    a,b,c,d=z.unbind(-1)
    return torch.stack([a,b,c,d,(a+c)*.5,(a+b+c+d)*.25],dim=-1)


@torch.no_grad()
def evaluate(model,d,size,device):
    model.eval()
    scores=torch.cat([rank(model(x,m)).cpu() for x,m,*_ in d.batches(size,device=device)])
    assert torch.isfinite(scores).all()
    z=scores.numpy()
    gaps=z-z[:,0,None]
    gaps[~d.mask]=-1.e6
    gaps[:,0]=-1.e6
    choice=gaps.argmax(1)
    top=gaps.max(1)
    metrics={}
    for k in range(gaps.shape[2]):
        for threshold in (.03,.1,.25,.5,1.,2.):
            key=f'h{k}t{round(threshold*100)}'
            metrics[key]=compare(d,np.where(top[:,k]>threshold,choice[:,k],0))
    return metrics


def fit(a):
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32=False
    gen=np.random.default_rng(a.seed)
    dev=Trials(a.valid)
    train=Trials(a.train,a.limit)
    d,t=dev.meta['configuration']['seed'],train.meta['configuration']['seed']
    assert d+dev.num<=t or t+train.num<=d
    assert dev.meta['outcomes']!=train.meta['outcomes']
    net=Rule(a.dropout).to(a.device)
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,eps=1.e-6,weight_decay=.01)
    a.out.mkdir(exist_ok=False)
    experts={k:compare(dev,dev.x[:,:,227+k].argmax(1)) for k in (0,1)}
    config=dict(args=vars(a),train=train.meta,valid=dev.meta,experts=experts,
                script=digest(Path(__file__)),torch=torch.__version__)
    (a.out/'args.json').write_text(json.dumps(config,indent=2,default=str)+'\n')
    print('training',train.meta['games'],train.n,len(train.record),'valid',dev.n,experts,flush=True)
    history=[]
    for epoch in range(1,a.epochs+1):
        net.train()
        for pg in opt.param_groups:
            pg['lr']=a.lr*(.25+.75*math.cos(.5*math.pi*(epoch-1)/a.epochs))
        losses=[]
        for batch in train.batches(a.batch,gen,a.device):
            opt.zero_grad(set_to_none=True)
            loss=objective(net,batch,a.aux,a.anchor)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            losses.append(loss.detach())
        avg=float(torch.stack(losses).mean())
        assert math.isfinite(avg)
        metrics=evaluate(net,dev,4096,a.device)
        torch.save(net.state_dict(),a.out/f'pivot-{epoch}.pt')
        sha=net.save(a.out/f'pivot-{epoch}.bin')
        history.append(dict(epoch=epoch,fit=avg,metrics=metrics,sha=sha))
        (a.out/'report.json').write_text(json.dumps(history,indent=2)+'\n')
        print(epoch,round(avg,5),metrics['h0t25'],metrics['h4t25'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--train',type=Path,default=Path('out/study/pivot-train'))
    p.add_argument('--valid',type=Path,default=Path('out/study/pivot-valid'))
    p.add_argument('--limit',type=int)
    p.add_argument('--epochs',type=int,default=10)
    p.add_argument('--batch',type=int,default=1536)
    p.add_argument('--seed',type=int,default=85010357)
    p.add_argument('--aux',type=float,default=.55)
    p.add_argument('--dropout',type=float,default=.15)
    p.add_argument('--lr',type=float,default=.002)
    p.add_argument('--anchor',action='store_true')
    p.add_argument('--device',default='cuda')
    fit(p.parse_args())
