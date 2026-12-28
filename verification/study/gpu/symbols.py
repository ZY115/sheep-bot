"""Learn the joint distribution over new symbols and immediate playability.

Input comes exclusively from a public View plus past forecasts. Label rows
are counts of genuinely new symbols, with a separate directly-lit subset.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Observations:
    def __init__(self,folder,games):
        seed=[];n=m=0
        with (folder/'cases.csv').open() as f:
            lines=csv.DictReader(f)
            for game in range(games):
                r=next(lines);assert int(r['case'])==game
                seed.append(int(r['seed']))
                n+=int(r['examples']);m+=int(r['rows'])
        assert seed==list(range(seed[0],seed[0]+games))
        self.meta=np.memmap(folder/'index',dtype='<i4',mode='r',shape=(n,8))
        self.rows=np.memmap(folder/'rows',dtype='<i2',mode='c',shape=(m,130))
        self.n=n
        self.sizes=self.meta[:,2].astype(np.int64)
        assert self.sizes.min()>=2 and self.sizes.max()<=20 and self.sizes.sum()==m
        assert self.meta[:,0].max()<games and (np.diff(self.meta[:,0])>=0).all()
        self.starts=self.sizes.cumsum()-self.sizes
        self.info=dict(source=folder.as_posix(),games=games,seed=seed[0],samples=n,symbols=m,
                       index=hashlib.sha256(self.meta).hexdigest(),rows=hashlib.sha256(self.rows).hexdigest())

    def groups(self,batch,random=None):
        count=4*batch
        order=np.arange(0,self.n,count)
        if random is not None:random.shuffle(order)
        for a in order:
            b=min(a+count,self.n);base=self.starts[a]
            raw=torch.as_tensor(self.rows[base:base+self.sizes[a:b].sum()],device='cuda')
            origins=torch.tensor(self.starts[a:b]-base,device='cuda')
            meta=torch.tensor(self.meta[a:b],device='cuda')
            ids=torch.arange(b-a,device='cuda')
            if random is not None:ids=ids[torch.randperm(len(ids),device='cuda')]
            col=torch.arange(self.sizes[a:b].max(),device='cuda')
            for ii in ids.split(batch):
                keep=col[None,:]<meta[ii,2,None]
                index=torch.where(keep,origins[ii,None]+col[None,:],0)
                values=raw[index]
                x=values[:,:,2:].view(torch.float16).float().masked_fill_(~keep[:,:,None],0.)
                y=values[:,:,:2].float()*keep[:,:,None]
                yield x,keep,y,meta[ii]


class Regressor(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed=nn.Linear(128,64)
        self.classify=nn.Linear(64,64)
        self.situation=nn.Linear(128,64,bias=False)
        self.next=nn.Linear(64,64)
        self.scores=nn.Linear(64,2)
        self.amount=nn.Linear(64,2)

    def forward(self,x,mask):
        u=F.silu(self.embed(x))
        observed=u*mask[:,:,None]
        context=torch.cat((observed.sum(1)*.0625,observed.amax(1).clamp_min(0)),dim=1)
        shared=self.situation(context)
        rows=F.silu(self.classify(u)+shared[:,None])
        logits=self.scores(F.silu(self.next(rows))).float()
        # Learn a residual on top of the online predictor. Last class
        # includes the probability of all symbols not previously observed.
        all_logit=logits[:,:,0]+1.5*x[:,:,103]
        bright_logit=all_logit+logits[:,:,1]
        z=torch.stack((all_logit,bright_logit),dim=2)
        # The mean number of new tiles and the conditional directly playable
        # fraction are identified separately. Their expectations may be <1.
        count=self.amount(F.silu(shared)).float()
        log_count=count[:,0].clamp(-16.,3.)
        return z.masked_fill(~mask[:,:,None],-1.e6),log_count,count[:,1]


def fit(net,sample,weight):
    x,mask,y,meta=sample
    with torch.autocast('cuda',dtype=torch.bfloat16):
        z,log_count,bright=net(x,mask)
    logp=z.log_softmax(1)
    seen=y.sum(1)
    bce=F.softplus(bright)*seen[:,0]-bright*seen[:,1]
    number=log_count.exp()-log_count*seen[:,0]
    per=-(y*logp).sum(1)
    loss=per[:,0]+weight*per[:,1]+.4*number+.7*bce
    return loss.mean()


@torch.no_grad()
def evaluate(net,data,batch):
    sources=['old','online','learned','direct']
    parts=['all','pile','lit','pair']
    totals=torch.zeros(len(sources),len(parts),7,dtype=torch.float64,device='cuda')
    counts=torch.zeros(6,dtype=torch.float64,device='cuda')
    for x,mask,y,meta in data.groups(batch):
        z,log_count,c=net(x,mask)
        probs=z.softmax(1)
        n=log_count.exp()
        active=meta[:,5].bool()
        true=y.sum(1)
        pred=torch.stack((n,n*c.sigmoid()),1)
        counts[:2]+=true.sum(0)
        counts[2:4]+=pred.sum(0)
        counts[4:]+=(true-pred).abs().sum(0)
        expert=(x[:,:,[93,103]]*2.-2.7).masked_fill(~mask[:,:,None],-1.e6).softmax(1)
        need=x[:,:,108]>.5
        for i,p in enumerate([expert[:,:,0],expert[:,:,1],probs[:,:,0],probs[:,:,1]]):
            p=p.float()
            single=p.argmax(1)
            log=p.clamp_min(1.e-26).log()
            mass=(p*need).sum(1)
            for b,(label,eligible) in enumerate(((0,active),(0,active&(meta[:,3]>0)),
                                                   (1,active),(1,active&need.any(1)))):
                t=y[:,:,label]*eligible[:,None]
                length=t.sum(1);third=(t*need).sum(1)
                totals[i,b]+=torch.stack((length.sum(),t.gather(1,single[:,None]).sum(),
                                      -(log*t).sum(),((1+p.square().sum(1))*length-2*(p*t).sum(1)).sum(),
                                      third.sum(),(mass*length).sum(),
                                      (mass.square()*length+(1-2*mass)*third).sum()))
    result={}
    for k,blocks in zip(sources,totals.tolist()):
        for name,(n,hit,ll,brier,third,mass,error) in zip(parts,blocks):
            result[k+'_'+name]=dict(n=int(n),hit=round(hit/max(1,n),6),loss=round(ll/max(1,n),6),
                                      brier=round(brier/max(1,n),6),third=int(third),mass=round(mass,3),
                                      error=round(error/max(1,n),6))
    result['amount']=counts.tolist()
    return result

def export(net,dest):
    with dest.open('xb') as f:
        f.write(b'SC01')
        for m in (net.embed,net.classify,net.situation,net.next,net.scores,net.amount):
            for param in (m.weight.T,m.bias):
                if param is None:continue
                a=param.detach().cpu().numpy()
                assert np.isfinite(a).all()
                np.ascontiguousarray(a,dtype='<f4').tofile(f)
    return hashlib.sha256(dest.read_bytes()).hexdigest()


def main(a):
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    rng=np.random.default_rng(a.seed)
    torch.backends.cuda.matmul.allow_tf32=True
    train=Observations(a.train,a.games)
    test=Observations(a.test,a.check)
    lo,hi=sorted([train.info,test.info],key=lambda r:r['seed'])
    assert lo['seed']+lo['games']<=hi['seed']
    a.out.mkdir(exist_ok=False,parents=True)
    config=dict(args=vars(a),train=train.info,test=test.info,torch=torch.__version__,device=torch.cuda.get_device_name())
    (a.out/'args.json').write_text(json.dumps(config,indent=2,default=str)+'\n')
    print('training',train.n,'check',test.n,flush=True)
    net=Regressor().cuda()
    if a.init:net.load_state_dict(torch.load(a.init,map_location='cpu',weights_only=True))
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,eps=1.e-5,weight_decay=.002,fused=True)
    history=[]
    for i in range(1,a.epochs+1):
        opt.param_groups[0]['lr']=a.lr*(.1+.9*math.cos(.5*math.pi*(i-1)/a.epochs))
        running=torch.zeros((),device='cuda')
        for sample in train.groups(a.batch,rng):
            opt.zero_grad(set_to_none=True)
            loss=fit(net,sample,a.direct)
            loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
            opt.step();running+=loss.detach()*len(sample[0])
        value=float(running)/train.n
        if not math.isfinite(value):raise ValueError('diverged')
        report=evaluate(net,test,a.batch)
        path=a.out/f'symbol-{i}.pt'
        torch.save(net.state_dict(),path)
        digest=export(net,path.with_suffix('.bin'))
        history.append(dict(epoch=i,loss=value,report=report,sha=digest))
        (a.out/'report.json').write_text(json.dumps(history,indent=2)+'\n')
        print(i,round(value,5),*[report[k]['hit'] for k in ('online_all','learned_all',
              'online_pile','learned_pile','online_lit','direct_lit')],report['direct_pair']['error'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('out','train','test'):p.add_argument(key,type=Path)
    p.add_argument('--games',type=int,default=32768)
    p.add_argument('--check',type=int,default=2048)
    p.add_argument('--direct',type=float,default=1.7)
    p.add_argument('--seed',type=int,default=8673311)
    p.add_argument('--epochs',type=int,default=10)
    p.add_argument('--batch',type=int,default=2048)
    p.add_argument('--lr',type=float,default=.002)
    p.add_argument('--init',type=Path)
    main(p.parse_args())
