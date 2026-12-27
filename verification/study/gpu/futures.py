"""Fit preferences under partially certified full-information continuations.

Only 320 public numbers per action go to the model. The four additional
losses are masked when either contender's interval straddles the target.
The final head always compares the original blind continuations.
"""
from switches import Data,Contrast,export,signature,utility
import argparse
import json
import math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F


def attach(data,paths,targets):
    b=np.concatenate([np.fromfile(x,'u1').reshape(-1,5,4,2) for x in paths])[:data.n]
    assert len(b)==data.n
    sites=np.memmap(data.base/'sites',dtype='<i4',mode='c',shape=(data.n,38))
    n=np.loadtxt(data.base/'cases.csv',skiprows=1,delimiter=',',usecols=1,dtype=int)[sites[:,0]]
    remaining=n//3-sites[:,7]
    valid=np.arange(5)[None,:]<sites[:,3,None]
    outcomes=sites[:,8:].reshape(-1,5,6)
    assert (b[:,:,-1,0][valid]>=(outcomes[:,:,4]-sites[:,7,None])[valid]).all()
    assert not np.any(b[~valid])
    # Higher caps can replay tighter proofs. Conversely, obstruction under
    # a looser cap rules out the same target with fewer free spaces.
    low=np.maximum.accumulate(b[:,:,:,0],axis=2)
    high=np.minimum.accumulate(b[:,:,::-1,1],axis=2)[:,:,::-1]
    assert np.all(low<=high) and np.all(high<=remaining[:,None,None])
    assert not np.any((outcomes[:,:,3]==n[:,None])&(low[:,:,3]<remaining[:,None]))
    y=[data.y[:,:,-1]]
    report=[]
    for cap,steps in reversed(targets):
        goal=np.minimum(steps,remaining)[:,None]
        yes=low[:,:,cap-4]>=goal
        no=high[:,:,cap-4]<goal
        joint=(yes|no)
        both=joint[:,0,None]&joint[:,1:]
        ans=np.where(both,2*yes[:,0,None]+yes[:,1:],-1)
        y.insert(0,torch.from_numpy(ans.astype(np.int64)))
        a=np.where(data.mask.numpy(),ans,-1)
        report.insert(0,dict(cap=cap,groups=steps,classified=int((a>=0).sum()),
                        gains=int((a==1).sum()),losses=int((a==2).sum()),
                        rescued_sites=int((a==1).any(1).sum())))
    data.y=torch.stack(y,dim=2)
    data.info.update(certificates={str(f):signature(f) for f in paths},targets=report)
    print(data.n,report,flush=True)


def objective(model,sample,a):
    _,x,mask,y,same=sample
    with torch.autocast('cuda',dtype=torch.bfloat16):
        z=model(x)
    p=z[:,:,:20].reshape(*y.shape,4)
    support=mask[:,:,None]&(y>=0)
    swing=((y==1)|(y==2))&support
    # Balance marginal positive vs negative alarms only through their joint
    # weight. Explicitly study the effect on the final blind head.
    terms=-F.log_softmax(p,-1).gather(3,y.clamp_min(0).unsqueeze(3)).squeeze(3)
    weight=(support+(a.boost-1.)*swing)
    cost=(terms*weight).sum((0,1))/weight.sum((0,1)).clamp_min(1)
    if a.direction:
        des=F.binary_cross_entropy_with_logits(p[:,:,:,1]-p[:,:,:,2],(y==1).float(),reduction='none')
        cost+=a.direction*(des*swing).sum((0,1))/swing.sum((0,1)).clamp_min(1)
    converge=F.binary_cross_entropy_with_logits(z[:,:,20],same.float(),reduction='none')
    return a.oracle*cost[:4].mean()+cost[4]+a.join*(converge*mask).sum()/mask.sum().clamp_min(1)


@torch.no_grad()
def assess(net,data,batch):
    net.eval()
    z=torch.cat([net(x).cpu() for _,x,*_ in data.batches(batch)])
    assert torch.isfinite(z).all()
    val=data.y
    mask=data.mask.unsqueeze(-1)&(val>=0)
    q=z[:,:,:20].view(*val.shape,4)
    cost=-F.log_softmax(q,-1).gather(3,val.clamp_min(0).unsqueeze(-1)).squeeze(-1)
    loss=((cost*mask).sum((0,1))/mask.sum((0,1)).clamp_min(1)).tolist()
    results={}
    for mode,v in utility(z).items():
        chosen,index=v[:,:3].masked_fill(~data.mask[:,:3],-1.e7).max(1)
        ix=torch.arange(len(index))
        for cut in [0,.01,.03,.06,.12]:
            use=(chosen>cut)
            status=val[ix,index,4]
            plus=use&(status==1)
            minus=use&(status==2)
            diff=(plus.int()-minus.int()).float()
            cluster=torch.zeros(data.total).scatter_add_(0,data.games.long(),diff)
            results[f'{mode}-{cut}']=dict(use=int(use.sum()),gain=int(plus.sum()),loss=int(minus.sum()),
                    net=int(diff.sum()),cluster95=round(1.96*math.sqrt(data.total)*cluster.std().item(),1))
    return loss,results


def main(a):
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    gen=np.random.default_rng(a.seed)
    torch.backends.cuda.matmul.allow_tf32=True
    train=Data(a.train,a.games,sorted(a.train.glob('features-*')))
    validation=Data(a.test,4096,[a.test/'features'])
    assert train.info['seed']!=validation.info['seed']
    modes=[[(6,6),(7,3),(7,9),(7,120)],[(7,1),(7,3),(7,9),(7,18)],
           [(5,3),(6,3),(6,9),(7,12)],[(7,3),(7,6),(7,12),(7,120)]]
    attach(train,a.shards,modes[a.mode])
    attach(validation,[a.valid],modes[a.mode])
    model=Contrast().cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.01,eps=1.e-5,fused=True)
    a.out.mkdir(exist_ok=False,parents=True)
    info=dict(train=train.info,validation=validation.info,args=vars(a),torch=torch.__version__,device=torch.cuda.get_device_name())
    (a.out/'args.json').write_text(json.dumps(info,indent=2,default=str)+'\n')
    report=[]
    for k in range(1,a.epochs+1):
        opt.param_groups[0]['lr']=a.lr*(.2+.8*math.cos(math.pi*.5*(k-1)/a.epochs))
        model.train()
        total=torch.zeros((),device='cuda')
        seen=0
        for sample in train.batches(a.batch,gen):
            loss=objective(model,sample,a)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            seen+=1
            total+=loss.detach()
        values,metrics=assess(model,validation,a.batch)
        prefix=a.out/f'switch-{k}'
        torch.save(model.state_dict(),prefix.with_suffix('.pt'))
        digest=export(model,prefix.with_suffix('.bin'))
        report.append(dict(epoch=k,loss=values,fit=round((total/seen).item(),7),scores=metrics,sha=digest))
        (a.out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        print(k,round(values[-1],6),metrics['terminal-0.03'],metrics['long-0.01'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('shards',type=Path,nargs='+')
    p.add_argument('--train',default=Path('out/study/duals-train'),type=Path)
    p.add_argument('--test',default=Path('out/study/duals-check'),type=Path)
    p.add_argument('--valid',default=Path('out/study/band-check.bin'),type=Path)
    p.add_argument('--games',default=65536,type=int)
    p.add_argument('--lr',default=.0015,type=float)
    p.add_argument('--epochs',default=10,type=int)
    p.add_argument('--mode',default=0,type=int,choices=range(4))
    p.add_argument('--batch',default=1024,type=int)
    p.add_argument('--seed',default=99316849,type=int)
    p.add_argument('--boost',default=6.,type=float)
    p.add_argument('--join',default=.1,type=float)
    p.add_argument('--direction',default=.05,type=float)
    p.add_argument('--oracle',default=1.,type=float)
    main(p.parse_args())
