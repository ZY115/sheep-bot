"""Train a paired deviation model with shared action encoders on the Windows GPU."""
from foundation import WORK,ROOT,sys,json,Path,sha,sha256,subprocess
from growth import PER,SHARDS
from time import perf_counter
import numpy as np
import torch
from torch import nn
import copy, math, argparse

HEAD=28
SHARED,BRANCH=96,224
WIDTH=HEAD+SHARED+2*BRANCH
LAYOUT=[320,160,80,240,96,48,8]
DEVICE='cuda'


def load(args):
    src=WORK/args.source
    assert args.source.isalnum() and 0<args.count<=SHARDS
    settings=json.loads((src/'settings.json').read_text())
    files=[src/(str(i)+'.bin') for i in range(0,args.count*PER,16)]
    total=sum(path.stat().st_size for path in files)//(2*WIDTH)
    # Keep the rows compact and interpret the two leading integer IDs only on
    # the host. They are used for split integrity, never as model inputs.
    assert total>0
    free,_=torch.cuda.mem_get_info()
    local=2*total*WIDTH<=free-3_200_000_000
    raw=torch.empty((total,WIDTH-4),device=DEVICE if local else 'cpu',dtype=torch.int16)
    keys=np.empty(total,dtype='i')
    sites=np.empty(total,dtype='i')
    count=0;digest=sha256()
    for i in range(0,len(files),128):
        buf=[]
        for path in files[i:i+128]:
            body=path.read_bytes()
            digest.update(sha256(body).digest())
            block=np.frombuffer(body,'<i2').reshape(-1,WIDTH)
            j=int(path.stem)
            ids=block.view('<i4')[:,0]
            assert len(block)>0 and ids.min()>=j and ids.max()<j+16
            buf.append(block)
        part=np.concatenate(buf)
        n=len(part)
        keys[count:count+n]=part.view('<i4')[:,0]
        sites[count:count+n]=part.view('<i4')[:,1]
        assert (part[:,4]!=part[:,16]).all()
        assert (part[:,5]+part[:,6]==part[:,17]+part[:,18]).all()
        raw[count:count+n].copy_(torch.from_numpy(part[:,4:]))
        count+=n
    assert count==total and (keys[1:]>=keys[:-1]).all()
    train=keys%20!=19
    indices=np.flatnonzero(np.r_[True,(keys[1:]!=keys[:-1])|(sites[1:]!=sites[:-1])])
    sizes=np.diff(np.r_[indices,total])
    assert sizes.min()>=1 and sizes.max()<=8
    held_size=sizes[~train[indices]]
    train_idx=torch.tensor(np.flatnonzero(train),device=DEVICE)
    valid_idx=torch.tensor(np.flatnonzero(~train),device=DEVICE)
    meta=dict(settings=settings,data=digest.hexdigest(),train=int(train.sum()),held=int((~train).sum()),
              train_sites=int(train[indices].sum()),held_sites=int(len(held_size)),pairs=total)
    print('resident',local,'pairs',total,'states',len(indices),'held',len(valid_idx),flush=True)
    def rows(idx):
        if local:v=raw[idx]
        else:v=raw[idx.cpu()].to(DEVICE)
        return v[:,:24].float().view(-1,2,12),v[:,24:].view(torch.float16)
    return rows,train_idx,valid_idx,meta,held_size


class Learner(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(320,160),nn.SiLU(),nn.Dropout(.5*d),
                                   nn.Linear(160,80),nn.SiLU())
        self.compare=nn.Sequential(nn.Linear(240,96),nn.SiLU(),nn.Dropout(d),
                                   nn.Linear(96,48),nn.SiLU(),nn.Dropout(.65*d),nn.Linear(48,8))

    def forward(self,x):
        h=self.encoder(x)
        a,b=h[:,1],h[:,0]
        gap=(a-b).abs()
        pos=self.compare(torch.cat((a,b,gap),1)).float()
        neg=self.compare(torch.cat((b,a,gap),1)).float()
        return torch.stack([pos,torch.zeros_like(pos),neg],-1)


def export(dest,net,mean,scale):
    values=[mean,scale]
    for part in [net.encoder,net.compare]:
        for layer in part:
            if isinstance(layer,nn.Linear):values.extend([layer.weight.T,layer.bias])
    with dest.open('xb') as f:
        for v in values:f.write(v.detach().cpu().numpy().astype('<f4').tobytes())


def utility(t):
    act,left,gain,steps,before,spent,remaining,a8,a16,a32,clear,jam=t.unbind(-1)
    win=(left==0).float()
    def hit(v):return torch.maximum(win,(gain>=v).float())
    return torch.stack([win,torch.exp(-left/9),torch.exp(-left/24),gain/(gain+left).clamp(min=1),
                        hit(9),hit(3),torch.maximum(win,(before>=1).float()),torch.minimum(a32/10,torch.ones_like(win))],-1)


def inputs(x):
    c=x[:,:SHARED][:,None,:].expand(-1,2,-1)
    a=x[:,SHARED:].reshape(-1,2,BRANCH)
    return torch.cat((c,a),-1)


def train(cfg):
    assert __debug__ and sys.platform=='win32' and torch.cuda.is_available()
    assert cfg.name.isalnum()
    dest=WORK/cfg.name;dest.mkdir()
    moment=perf_counter()
    torch.set_num_threads(1);torch.manual_seed(cfg.seed)
    torch.backends.cuda.matmul.allow_tf32=True
    model=Learner(cfg.dropout).to(DEVICE)
    opt=torch.optim.AdamW(model.parameters(),lr=cfg.lr,weight_decay=.04,fused=True)
    get,fit,test,meta,sizes=load(cfg)
    sample=fit[torch.randperm(len(fit),device=DEVICE)[:60000]]
    _,x=get(sample)
    std,mean=torch.std_mean(inputs(x).float().flatten(0,1),0)
    scale=std.clamp(min=.14)
    assert torch.isfinite(mean).all() and torch.isfinite(std).all()
    weights=torch.tensor([2.,1.15,.9,.55,.5,.45,.35,.35],device=DEVICE)
    value=torch.tensor([.69,.14,.09,.03,.025,.02,.005,0.],device=DEVICE)
    meta.update(layout=LAYOUT,activation='SiLU',code=sha(Path(__file__)),args=vars(cfg),
                head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                torch=str(torch.__version__),device=torch.cuda.get_device_name())
    def step(idx,update):
        t,x=get(idx)
        z=((inputs(x).float()-mean)/scale).clamp(-10,10)
        if cfg.flat:z[:,:,256:]=0.
        if cfg.no_prior:z[:,:,242:246]=0.
        v=utility(t)
        truth=v[:,1]-v[:,0]
        label=torch.stack([truth.relu(),1-truth.abs(),(-truth).relu()],dim=2)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            logits=model(z)
        logp=logits.log_softmax(2)
        loss=(-(label*logp).sum(2)*weights).sum(1)/weights.sum()
        p=logp.exp()
        diff=p[:,:,0]-p[:,:,2]
        score=diff@value
        true=truth@value
        pair=(score-true).square()+.15*(diff[:,0]-truth[:,0]).square()
        if update:
            a=t[:,:,0]
            item=((a<-24)|(a>=1000)).any(1)
            return ((loss+cfg.paired*pair)*(1+cfg.item*item)).mean()
        return torch.stack((loss,pair,score,true,truth[:,0],t[:,0,0],t[:,1,0],p[:,0,2]),1)
    width=int(sizes.max())
    starts=np.r_[0,np.cumsum(sizes)[:-1]]
    mat=starts[:,None]+np.where(np.arange(width)<sizes[:,None],np.arange(width),0)
    matrix=torch.tensor(mat,device=DEVICE)

    best=float('inf');history=[]
    for epoch in range(cfg.epochs):
        model.train()
        opt.param_groups[0]['lr']=cfg.lr*min(.55+epoch*.45,1.)*(.08+.92*math.cos(math.pi*epoch/(2*cfg.epochs))**2)
        losses=[]
        for idx in fit[torch.randperm(len(fit),device=DEVICE)].split(cfg.batch):
            opt.zero_grad(set_to_none=True)
            loss=step(idx,True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
            opt.step()
            losses.append(loss.detach())
        model.eval()
        with torch.no_grad():
            val=torch.cat([step(idx,False) for idx in test.split(cfg.batch)])
            ce,pair=val[:,:2].mean(0).tolist()
            metric=pair+.05*ce
            cost=float(torch.stack(losses).mean().item())
            assert math.isfinite(cost) and math.isfinite(metric)
            stats=dict(epoch=epoch+1,ce=ce,pair=pair,metric=metric,loss=cost)
            for family in ('all','tap','item'):
                score=val[:,2]
                if family!='all':
                    mask=((val[:,5:7]<-24)|(val[:,5:7]>=1000)).any(1)
                    score=score.masked_fill(mask if family=='tap' else ~mask,-20.)
                winner=matrix.gather(1,score[matrix].argmax(1,keepdim=True))[:,0]
                use=score[winner]>cfg.margin
                change=val[winner,4]*use
                stats[family]=dict(count=int(use.sum().item()),up=int((change>0).sum().item()),
                    down=int((change<0).sum().item()),utility=float((val[winner,3]*use).mean().item()))
            if metric<best:
                best=metric;chosen=copy.deepcopy(model);meta['selected']=epoch+1
            history.append(stats)
            print(epoch+1,round(metric,7),' '.join(str(stats[k]['up'])+'/'+str(stats[k]['down'])
                         for k in ('all','tap','item')),round(perf_counter()-moment,1),flush=True)
    export(dest/'net.bin',chosen,mean,scale)
    meta.update(history=history,weights=sha(dest/'net.bin'))
    (dest/'fit.json').write_text(json.dumps(meta,sort_keys=True,indent=2)+'\n',newline='\n')
    print('selected',meta['selected'],meta['weights'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--source',default='expansion')
    p.add_argument('--count',type=int,default=120)
    p.add_argument('--batch',type=int,default=4096)
    p.add_argument('--dropout',type=float,default=.17)
    p.add_argument('--lr',type=float,default=.002)
    p.add_argument('--epochs',type=int,default=14)
    p.add_argument('--seed',type=int,default=53682)
    p.add_argument('--item',type=float,default=.45)
    p.add_argument('--paired',type=float,default=2.)
    p.add_argument('--margin',type=float,default=.012)
    p.add_argument('--flat',action='store_true')
    p.add_argument('--no-prior',action='store_true')
    train(p.parse_args())
