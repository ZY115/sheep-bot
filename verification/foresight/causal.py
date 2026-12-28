"""Pairwise outcome probabilities with structural antisymmetry.

Each comparison has three outcomes (gain, no difference, loss). A shared
directional score network is evaluated in both orders. Changing the order
exchanges gain/loss logits; action and reference share every parameter.
"""
from pathlib import Path
import argparse, json, math, copy
from time import perf_counter
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from fit import records,MAX,D
from foundation import WORK,sha,sha256,sys,subprocess

INPUT=480
LAYOUT=[INPUT,160,80,240,96,48,8]


def images(args):
    x,y,fit,test,meta=records(args)
    h=sha256()
    aux=[]
    for k in range(0,args.limit,16):
        path=WORK/args.future/(str(k)+'.bin')
        d=np.fromfile(path,'<i2').reshape(-1,74)
        base=np.fromfile(WORK/args.samples/path.name,'<i2').reshape(-1,440)
        assert (d[:,:9]==base[:,:9]).all()
        aux.append(d[:,10:].copy().view('<f2'))
        h.update(bytes.fromhex(sha(path)))
    z=torch.from_numpy(np.concatenate(aux)).to(D)
    assert torch.isfinite(z).all() and len(z)==len(x)
    if args.sampler=='cuda':
        folder=WORK/args.future
        pin=json.loads((folder/'settings.json').read_text())
        ledger=json.loads((folder/f'batch0-{args.limit}.json').read_text())
        assert ledger['hash']==h.hexdigest() and ledger['arms']==len(x)
        assert pin['trials'] in (64,128,256,512) and ledger['cpu_arms']>0
        pin.update(ledger=ledger)
    else:
        exe=WORK/(args.sampler+'.exe')
        pin=json.loads(exe.with_suffix('.json').read_text())
        assert pin['target']=='project' and pin['program']==sha(exe)
    meta.update(project=pin,simulation=h.hexdigest())
    if args.flat:z.zero_()
    x=torch.cat((x,z),dim=-1)
    return x,y,fit,test,meta


class Matched(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(INPUT,160),nn.SiLU(),nn.Dropout(d*.55),
                                      nn.Linear(160,80),nn.SiLU())
        self.delta=nn.Sequential(nn.Linear(240,96),nn.SiLU(),nn.Dropout(d),
                                  nn.Linear(96,48),nn.SiLU(),nn.Dropout(d*.6),nn.Linear(48,8))

    def forward(self,x,ref):
        a=self.encoder(x)
        b=a[torch.arange(len(a),device=D),ref][:,None,:].expand_as(a)
        d=a-b
        u=self.delta(torch.cat([a,b,d.abs()],dim=-1)).float()
        v=self.delta(torch.cat([b,a,d.abs()],dim=-1)).float()
        return torch.stack([u,torch.zeros_like(u),v],dim=-1)


def export(name,model,mean,scale):
    pieces=[mean,scale]
    for section in [model.encoder,model.delta]:
        for layer in section:
            if isinstance(layer,nn.Linear):pieces.extend([layer.weight.T,layer.bias])
    with name.open('xb') as f:
        for t in pieces:f.write(t.detach().cpu().numpy().astype('<f4').tobytes())


def run(cfg):
    assert __debug__ and sys.platform=='win32' and torch.cuda.is_available()
    assert all(s.isalnum() for s in [cfg.name,cfg.samples,cfg.encoder,cfg.rollouts,cfg.future,cfg.sampler])
    assert 0<cfg.limit<=19200 and not cfg.limit%16
    dest=WORK/cfg.name
    dest.mkdir()
    started=perf_counter()
    torch.set_num_threads(1);torch.manual_seed(cfg.seed)
    torch.backends.cuda.matmul.allow_tf32=True
    model=Matched(cfg.dropout).to(D)
    opt=torch.optim.AdamW(model.parameters(),lr=cfg.lr,weight_decay=.05,fused=True)
    x,t,train,held,meta=images(cfg)
    sample=train[torch.randperm(len(train),device=D)[:100000]]
    chosen=sample[:,0]+(torch.rand(len(sample),device=D)*sample[:,1]).long()
    std,mean=torch.std_mean(x[chosen].float(),dim=0)
    scale=std.clamp(min=.12)
    for i in range(0,len(x),32768):
        block=x[i:i+32768]
        block.copy_(((block.float()-mean)/scale).clamp(-10,10))
    a,rank,free,one,three,six,nine,g,left,steps,stock,spent,reason,newfaces,bright,hit=t.T
    wins=(left==0).float()
    def reaches(n):return torch.maximum(wins,(g>=n).float())
    utility=torch.stack([wins,torch.exp(-left/10),torch.exp(-left/25),g/(g+left).clamp(min=1),
                         reaches(9),reaches(3),reaches(1),torch.minimum(free*.2,torch.ones_like(free))],dim=1)
    value=torch.tensor([.62,.16,.12,.04,.03,.02,.01,0.],device=D)
    w=torch.tensor([2.,1.1,1.,.65,.5,.4,.35,.35],device=D)
    axes=torch.arange(MAX,device=D)[None,:]
    item=(a<-24)|(a>=1000)
    meta.update(head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),args=vars(cfg),
                device=torch.cuda.get_device_name(),torch=str(torch.__version__),code=sha(Path(__file__)),
                loader=sha(Path(__file__).with_name('fit.py')),layout=LAYOUT,activation='SiLU')
    print('train / held-out roots',len(train),len(held),'arms',len(x),flush=True)

    def step(batch,update):
        st,num=batch.T
        z=torch.arange(len(batch),device=D)
        ids=(st[:,None]+axes).clamp(max=len(x)-1)
        if update:
            jitter=(torch.rand(len(batch),device=D)*num).long()
            ref=jitter*(torch.rand(len(batch),device=D)<cfg.jitter)
        else:ref=torch.zeros_like(st)
        ok=(axes<num[:,None])&(axes!=ref[:,None])
        target=utility[ids]
        diff=target-target[z,ref][:,None,:]
        labels=torch.stack((diff.relu(),1.-diff.abs(),(-diff).relu()),dim=-1)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            logits=model(x[ids],ref)
        logp=logits.log_softmax(-1)
        p=logp.exp()
        expect=p[...,0]-p[...,2]
        ce=(-(logp*labels).sum(-1)*w).sum(-1)/w.sum()
        delta=expect@value
        truth=diff@value
        error=(delta-truth).square()+.15*(diff[:,:,0]-expect[:,:,0]).square()
        def avg(v):return (v*ok).sum(1)/(num-1)
        if update:
            weight=1+cfg.item*item[ids].float()
            return avg(weight*(ce+cfg.paired*error)).mean()
        pick=delta.masked_fill(~ok,-10).argmax(1)
        go=delta[z,pick]>cfg.margin
        j=pick*go
        gain=diff[z,j,0]
        return torch.stack([avg(ce),avg(error),avg((p[:,:,0,0]-labels[:,:,0,0]).square()),
                            go.float(),(gain>0).float(),(gain<0).float(),truth[z,j],
                            delta[z,pick],truth[z,pick]],dim=1)

    best=float('inf');history=[]
    for epoch in range(cfg.epochs):
        model.train()
        opt.param_groups[0]['lr']=cfg.lr*min(.5+epoch*.5,1.)*(.12+.88*math.cos(math.pi*epoch/(2.*cfg.epochs))**2)
        losses=[]
        for batch in train[torch.randperm(len(train),device=D)].split(cfg.batch):
            opt.zero_grad(set_to_none=True)
            loss=step(batch,True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
            opt.step()
            losses.append(loss.detach())
        model.eval()
        with torch.no_grad():
            v=torch.cat([step(b,False) for b in held.split(cfg.batch)])
            ce,error,brier,go,up,down,delta,suggested,realized=v.mean(0).tolist()
            loss=float(torch.stack(losses).mean().item())
            metric=error+.06*ce+.05*brier
            assert math.isfinite(metric) and math.isfinite(loss)
            row=dict(epoch=epoch+1,loss=loss,ce=ce,pair=error,brier=brier,metric=metric,
                     changed=round(go*len(v)),up=round(up*len(v)),down=round(down*len(v)),
                     delta=delta,suggested=suggested,realized=realized)
            history.append(row)
            if metric<best:
                best=metric;meta['selected']=epoch+1;chosen=copy.deepcopy(model)
            print(epoch+1,round(metric,7),row['changed'],row['up'],row['down'],
                  round(delta,6),round(realized,6),flush=True)
    export(dest/'net.bin',chosen,mean,scale)
    meta.update(history=history,weights=sha(dest/'net.bin'))
    (dest/'fit.json').write_text(json.dumps(meta,indent=2,sort_keys=True)+'\n',newline='\n')
    print('selected',meta['selected'],'time',round(perf_counter()-started,1),meta['weights'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--samples',default='features')
    p.add_argument('--rollouts',default='branches')
    p.add_argument('--encoder',default='encode1')
    p.add_argument('--future',default='imaged')
    p.add_argument('--sampler',default='future1')
    p.add_argument('--limit',type=int,default=19200)
    p.add_argument('--dropout',type=float,default=.23)
    p.add_argument('--jitter',type=float,default=.08)
    p.add_argument('--seed',type=int,default=78231)
    p.add_argument('--epochs',type=int,default=12)
    p.add_argument('--lr',type=float,default=.0025)
    p.add_argument('--batch',type=int,default=512)
    p.add_argument('--margin',type=float,default=.015)
    p.add_argument('--item',type=float,default=.65)
    p.add_argument('--paired',type=float,default=2.)
    p.add_argument('--flat',action='store_true')
    run(p.parse_args())
