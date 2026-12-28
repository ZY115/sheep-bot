"""Learn action differences from groups of common-random-number full games."""
from foundation import sys,WORK,HERE,Path,sha,sha256,subprocess,json
sys.path.insert(0,str(HERE))
from causal import Matched,export
from growth import PER
import causal
import torch
import numpy as np
from torch import nn
from time import perf_counter
import argparse,math,copy

DEV='cuda'


def data(a):
    assert a.source.isalnum() and 0<a.count<=120
    root=WORK/a.source
    cfg=json.loads((root/'settings.json').read_text())
    width=cfg['width']
    assert width in (448,640) and a.width<=width and a.width in (320,448,width)
    src=WORK/cfg['source']
    k=cfg['requests']['trials']
    # Each record contains one header and a half-precision feature vector.
    # Allocate once. Large panels can otherwise briefly hold two whole copies.
    target=sum(json.loads((src/f'{i}.json').read_text())['arms'] for i in range(a.count))
    h=np.empty((target,6),'<i4')
    inputs=np.empty((target,a.width),'<f2')
    targets=np.empty((target,k,22),'<i4')
    cursor=0;digest=sha256()
    nskip=duplicate=0
    for part in range(a.count):
        stem=src/f'{part}.npy'
        assert sha(stem)==json.loads(stem.with_suffix('.json').read_text())['digest']
        y=np.load(stem,allow_pickle=False).reshape(-1,k,22)
        pieces=[]
        for i in range(part*PER,(part+1)*PER,16):
            b=(root/f'{i}.bin').read_bytes()
            digest.update(sha256(b).digest())
            pieces.append(np.frombuffer(b,'<i4').reshape(-1,6+width//2))
        digest.update(bytes.fromhex(sha(stem)))
        x=np.concatenate(pieces)
        assert np.array_equal(y[:,0,:4],x[:,:4])
        assert (y[:,:,4]==np.arange(k)).all()
        starts=np.flatnonzero(x[:,2]==0)
        lengths=np.diff(np.r_[starts,len(x)])
        assert lengths.min()>=2 and lengths.max()<=6
        # Two physically different but publicly exchangeable singles on the
        # reserve can have equal public action codes. Retain the first only.
        mat=starts[:,None]+np.minimum(np.arange(6),lengths[:,None]-1)
        unique=np.ones(len(x),bool)
        for j in range(1,6):
            dupe=(lengths>j)&(x[mat[:,j],4:5]==x[mat[:,:j],4]).any(1)
            unique[mat[dupe,j]]=False
        duplicate+=int((~unique).sum())
        keep=np.repeat(unique[mat].sum(1)>=2,lengths)&unique&(x[:,5]==1)
        nskip+=int((~keep).sum())
        span=slice(cursor,cursor+int(keep.sum()))
        h[span]=x[keep,:6]
        inputs[span]=x[keep,6:].view('<f2')[:,:a.width]
        targets[span]=y[keep]
        assert np.isfinite(inputs[span]).all()
        cursor=span.stop
    assert cursor+nskip==target
    h,x,y=h[:cursor],inputs[:cursor],targets[:cursor]
    starts=np.flatnonzero(h[:,2]==0)
    lengths=np.diff(np.r_[starts,len(x)])
    assert lengths.min()>=2 and lengths.max()<=6
    assert (h[:,0:2]==np.repeat(h[starts,0:2],lengths,axis=0)).all()
    assert (y[:,:,10]==y[:,0:1,10]).all()
    tr=h[starts,0]%20!=19
    meta=dict(raw=digest.hexdigest(),projection=cfg,arms=len(h),skip=nskip,duplicate=duplicate,
              train_sites=int(tr.sum()),held_sites=int((~tr).sum()),repetitions=k,
              trained_deals=int(len(np.unique(h[starts[tr],0]))),held_deals=int(len(np.unique(h[starts[~tr],0]))))
    return h,x,y,starts,lengths,tr,meta


def utility(y):
    left=y[:,:,7].float()
    available=y[:,:,10].float()
    steps=y[:,:,8].float()
    win=(left==0).float();gain=available-left
    def survive(n):return ((gain>=n)|(left==0)).float()
    nxt=y[:,:,14:18]
    delay=torch.where(nxt>1,nxt,steps[:,:,None]+1).min(2).values
    free=torch.maximum((delay/16).clamp(max=1),win*(delay>steps))
    return torch.stack([win,torch.exp(-left/30),torch.exp(-left/72),gain/available.clamp(min=1),
                        survive(27),survive(9),survive(3),free],-1)


def run(a):
    assert __debug__ and sys.platform=='win32' and torch.cuda.is_available() and a.name.isalnum()
    torch.set_num_threads(1);torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32=True
    causal.INPUT=a.width
    dest=WORK/a.name;dest.mkdir()
    net=Matched(a.dropout).to(DEV)
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,fused=True,weight_decay=.04)
    head,x,y,st,num,tr,meta=data(a)
    print('loaded',meta['arms'],'arms',len(st),'states',meta['held_sites'],'held',flush=True)
    cfg=vars(a).copy();cfg.update(flat=False,no_prior=False)
    meta.update(layout=[a.width,160,80,240,96,48,8],args=cfg,code=sha(Path(__file__)),
                framework=sha(HERE/'causal.py'),head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                torch=str(torch.__version__),device=torch.cuda.get_device_name(),activation='SiLU')
    ids=torch.tensor(st,dtype=torch.long,device=DEV)
    labels=torch.tensor(head[:,4],dtype=torch.long,device=DEV)
    fit=torch.tensor(np.flatnonzero(tr),device=DEV)
    held=torch.tensor(np.flatnonzero(~tr),device=DEV)
    size=torch.tensor(num,device=DEV)
    arms=torch.arange(6,device=DEV)[None,:]
    x=torch.tensor(x,device=DEV)
    stats=torch.empty((len(y),y.shape[1],8),device=DEV)
    for i in range(0,len(y),65536):
        stats[i:i+65536]=utility(torch.tensor(y[i:i+65536],device=DEV))
    del y,head
    price=torch.tensor([.62,.16,.12,.04,.03,.02,.01,0.],device=DEV)
    weights=torch.tensor([2.2,1.1,1.,.65,.50,.42,.30,.45],device=DEV)
    sample=fit[torch.randperm(len(fit),device=DEV)[:90000]]
    index=ids[sample]+(torch.rand(len(sample),device=DEV)*size[sample]).long()
    std,mean=torch.std_mean(x[index].float(),dim=0)
    scale=std.clamp(min=.12)
    for i in range(0,len(x),16384):
        r=x[i:i+16384]
        r.copy_(((r.float()-mean)/scale).clamp(-10,10))
    part=torch.ones(stats.size(1),device=DEV)
    part[stats.size(1)//2:]=a.latent
    part/=part.sum()

    def step(rows,update):
        n=size[rows];start=ids[rows]
        at=(start[:,None]+arms).clamp(max=len(x)-1)
        i=torch.arange(len(start),device=DEV)
        ref=torch.zeros_like(start)
        if update:
            ref=(torch.rand(len(start),device=DEV)*n).long()*(torch.rand(len(start),device=DEV)<a.jitter)
        valid=(arms<n[:,None])&(arms!=ref[:,None])
        truth=stats[at]-stats[start+ref][:,None,:,:]
        sign=torch.stack([truth.relu(),1-truth.abs(),(-truth).relu()],dim=-1)
        target=(sign*part[None,None,:,None,None]).sum(2)
        real=(truth*part[None,None,:,None]).sum(2)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            out=net(x[at],ref)
        log=out.log_softmax(3)
        p=log.exp()
        diff=p[:,:,:,0]-p[:,:,:,2]
        ce=(-(target*log).sum(3)*weights).sum(2)/weights.sum()
        estimate=diff@price;actual=real@price
        pair=(estimate-actual).square()+.2*(diff[:,:,0]-real[:,:,0]).square()
        cost=ce+a.paired*pair
        act=labels[at]
        used=(act<-24)|(act>=1000)
        def avg(v):return (valid*v).sum(1)/(n-1)
        if update:
            return avg(cost*(1+a.item*used)).mean()
        chosen=estimate.masked_fill(~valid,-99).argmax(1)
        rely=estimate[i,chosen]>a.margin
        gain=(truth[i,chosen,:,0]*rely[:,None]).mean(1)
        return torch.stack([avg(ce),avg(pair),rely,actual[i,chosen]*rely,gain,
                            (gain>0).float(),(gain<0).float(),used[i,chosen]*rely],1)
    best=float('inf');history=[];start=perf_counter()
    for epoch in range(a.epochs):
        net.train();losses=[]
        opt.param_groups[0]['lr']=a.lr*min(.55+epoch*.45,1.)*(.07+.93*math.cos(math.pi*epoch/(2*a.epochs))**2)
        for idx in fit[torch.randperm(len(fit),device=DEV)].split(a.batch):
            opt.zero_grad(set_to_none=True)
            loss=step(idx,True);loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.5)
            opt.step();losses.append(loss.detach())
        net.eval()
        with torch.no_grad():
            val=torch.cat([step(idx,False)for idx in held.split(a.batch)])
            ce,pair=val[:,:2].mean(0).tolist()
            candidates,gain,wins,up,down,items=val[:,2:].sum(0).tolist()
            metric=.06*ce+pair
            assert math.isfinite(metric)
            row=dict(epoch=epoch+1,fit=float(torch.stack(losses).mean()),ce=ce,pair=pair,metric=metric,
                     swaps=int(candidates),net=wins,utility=gain,positive=int(up),negative=int(down),items=int(items))
            if metric<best:
                chosen=copy.deepcopy(net);best=metric;meta['selected']=epoch+1
            history.append(row)
            print(epoch+1,round(metric,7),int(candidates),round(wins,2),int(up),int(down),
                  round(perf_counter()-start,1),flush=True)
    export(dest/'net.bin',chosen,mean,scale)
    meta.update(history=history,weights=sha(dest/'net.bin'))
    (dest/'fit.json').write_text(json.dumps(meta,sort_keys=True,indent=2)+'\n',newline='\n')
    print('selected',meta['selected'],meta['weights'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--source',default='joining')
    p.add_argument('--count',type=int,default=24)
    p.add_argument('--width',type=int,choices=(320,448,640),default=448)
    p.add_argument('--lr',type=float,default=.0024)
    p.add_argument('--batch',type=int,default=1024)
    p.add_argument('--epochs',type=int,default=12)
    p.add_argument('--item',type=float,default=.55)
    p.add_argument('--paired',type=float,default=2.3)
    p.add_argument('--latent',type=float,default=.65)
    p.add_argument('--seed',type=int,default=82317)
    p.add_argument('--jitter',type=float,default=.10)
    p.add_argument('--dropout',type=float,default=.25)
    p.add_argument('--margin',type=float,default=.015)
    run(p.parse_args())
