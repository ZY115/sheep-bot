"""Train an action critic with matched within-state differences on the Windows GPU."""
import argparse
import copy
import math
from time import perf_counter
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from foundation import WORK,ROOT,HERE,sha,sha256,sys,subprocess,json,Path

WIDTH=416
H=16
MAX=14
D='cuda'


def records(args):
    src=WORK/args.samples
    root=WORK/args.rollouts
    digest=sha256()
    raw_digest=sha256()
    chunks=[]
    for k in range(0,args.limit,16):
        p=src/(str(k)+'.bin')
        b=np.fromfile(p,dtype='<i2').reshape(-1,24+WIDTH)
        assert k<=b[:,0].min() and b[:,0].max()<k+16
        chunks.append(b)
        digest.update(bytes.fromhex(sha(p)))
        raw_digest.update(bytes.fromhex(sha(root/p.name)))
    if args.limit==19200:
        assert (root/'complete.sha256').read_text().strip()==raw_digest.hexdigest()
    info=json.loads((root/'settings.json').read_text())
    enc=json.loads((WORK/(args.encoder+'.json')).read_text())
    assert enc['target']=='encode' and sha(WORK/(args.encoder+'.exe'))==enc['program']
    raw=np.concatenate(chunks)
    del chunks
    key=raw[:,0].astype('i')
    start=np.flatnonzero(np.r_[True,(key[1:]!=key[:-1])|(raw[1:,4]!=raw[:-1,4])])
    widths=np.diff(np.r_[start,len(raw)])
    assert widths.min()>=2 and widths.max()<=MAX and (np.repeat(widths,widths)==raw[:,6]).all()
    assert (raw[:,8:24].min(axis=0)[[2,3,4,5,6,7,8,9,10,11]]>=0).all()
    assert (raw[:,8:24].max(axis=0)[[3,4,5,6]]<=1).all()
    x=torch.from_numpy(raw[:,24:].view('<f2')).to(D)
    values=torch.from_numpy(raw[:,8:24]).to(D).float()
    assert torch.isfinite(x).all()
    # All branches from a particular physical deal stay on one side of the split.
    # Use interleaved IDs so a prefix pilot can never train on a future model's validation deals.
    train=key[start]%10!=9
    indices=torch.tensor(start,device=D)
    widths=torch.tensor(widths,device=D)
    def data(flag):
        gate=torch.tensor(flag,device=D)
        return torch.stack((indices[gate],widths[gate]),dim=1)
    meta=dict(raw=raw_digest.hexdigest(),encoded=digest.hexdigest(),origin=info,encoder=enc,
              fit_deals=len(set(key[start[train]].tolist())),validation_deals=len(set(key[start[~train]].tolist())),
              fit_roots=int(train.sum()),validation_roots=int((~train).sum()),actions=len(raw))
    return x,values,data(train),data(~train),meta


def targets(raw):
    a,rank,before,one,three,six,nine,g,left,steps,stock,spent,reason,faces,bright,hit=raw.T
    win=(left==0).float()
    frac=g/(left+g).clamp(min=1)
    def reach(n):return torch.maximum(win,(g>=n).float())
    def before_next(n):return torch.maximum((before>=n).float(),win*(before==g))
    return torch.stack([win,torch.exp(-left/10),frac,reach(1),reach(3),reach(6),reach(12),reach(24),
                        before_next(1),before_next(3),before_next(9),spent/4,(faces>0).float(),
                        (bright>0).float(),hit,torch.exp(-left/25)],dim=1)


def export(path,net,mean,scale):
    arrays=[mean,scale]
    for m in net:
        if isinstance(m,nn.Linear):arrays.extend([m.weight.T,m.bias])
    with path.open('xb') as f:
        for t in arrays:f.write(t.detach().cpu().numpy().astype('<f4').tobytes())


def setup(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=True
    net=nn.Sequential(nn.Linear(WIDTH,192),nn.SiLU(),nn.Linear(192,96),nn.SiLU(),
                      nn.Linear(96,64),nn.SiLU(),nn.Linear(64,H)).to(D)
    opt=torch.optim.AdamW(net.parameters(),lr=args.lr,weight_decay=.015,fused=True)
    return net,opt


def fit(args):
    assert __debug__ and sys.platform=='win32' and torch.cuda.is_available()
    assert all(s.isalnum() for s in (args.name,args.samples,args.encoder,args.rollouts))
    assert 0<args.limit<=19200 and args.limit%16==0
    dest=WORK/args.name
    dest.mkdir()
    start=perf_counter()
    model,opt=setup(args)
    x,raw,train,validation,meta=records(args)
    target=targets(raw)
    sample=train[torch.randperm(len(train),device=D)[:60000]]
    # Estimate normalization only on training alternatives.
    rows=sample[:,0]+(torch.rand(len(sample),device=D)*sample[:,1]).long()
    st,mean=torch.std_mean(x[rows].float(),dim=0)
    scale=st.clamp(min=.15)
    for startrow in range(0,len(x),32768):
        part=x[startrow:startrow+32768]
        part.copy_(((part.float()-mean)/scale).clamp(-10,10))
    print('data',meta['fit_deals'],meta['validation_deals'],len(train),len(validation),len(x),flush=True)
    meta.update(head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                args=vars(args),device=torch.cuda.get_device_name(),torch=str(torch.__version__),
                fitter=sha(Path(__file__)),layout=[WIDTH,192,96,64,H],activation='SiLU')
    diff=torch.tensor([.46,.20,.06,.03,.035,.025,.04,.05,0.,0.,0.,0.,0.,0.,0.,.10],device=D)
    weight=torch.tensor([2.,1.,.5,.55,.6,.6,.75,.75,.65,.55,.5,.35,.15,.25,.25,1.],device=D)
    width=torch.arange(MAX,device=D)[None,:]
    def evaluate(batch,update):
        size=len(batch)
        start,count=batch.T
        indices=(start[:,None]+width).clamp(max=len(target)-1)
        valid=width<count[:,None]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            logits=model(x[indices].flatten(0,1))
        y=target[indices]
        z=logits.float().view(size,MAX,H)
        bce=(F.binary_cross_entropy_with_logits(z,y,reduction='none')*weight).sum(2)/weight.sum()
        bce=(bce*valid).sum(1)/count
        pred=z.sigmoid()
        q=pred@diff
        u=y@diff
        def center(v):return v-((v*valid).sum(1)/count)[:,None]
        # Exact mean squared error of all within-slate differences, up to a constant.
        d=center(q-u)
        pair=(d.square()*valid).sum(1)/count
        d2=center(pred[:,:,0]-y[:,:,0])
        sibling=(d2.square()*valid).sum(1)/count
        loss=bce+args.paired*(pair+.16*sibling)
        if update:return loss.mean()
        greedy=q.masked_fill(~valid,-1e5).argmax(1)
        rows=torch.arange(size,device=D)
        gap=q[rows,greedy]-q[:,0]
        picked=torch.where(gap>args.margin,greedy,0)
        gain=y[rows,picked,0]-y[:,0,0]
        return torch.stack([bce,pair,sibling,((pred[:,:,0]-y[:,:,0]).square()*valid).sum(1)/count,
                            (gain>0).float(),(gain<0).float(),(picked!=0).float(),u[rows,picked]-u[:,0]],dim=1)
    history=[]
    best=float('inf')
    for ep in range(args.epochs):
        model.train()
        lr=args.lr*min(1.,.4+ep*.3)*(.10+.90*math.cos(math.pi*ep/(2*args.epochs))**2)
        opt.param_groups[0]['lr']=lr
        totals=[]
        for batch in train[torch.randperm(len(train),device=D)].split(args.batch):
            opt.zero_grad(set_to_none=True)
            loss=evaluate(batch,True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
            opt.step()
            totals.append(loss.detach())
        model.eval()
        with torch.no_grad():
            results=torch.cat([evaluate(b,False) for b in validation.split(args.batch)])
            v,p,s,brier,gain,lost,edits,u=results.mean(0).tolist()
            loss=torch.stack(totals).mean().item()
            score=p+.16*s+.05*v
            assert math.isfinite(loss) and math.isfinite(score)
            row=dict(epoch=ep+1,loss=loss,bce=v,pair=p,sibling=s,brier=brier,score=score,
                     recovered=round(gain*len(results)),lost=round(lost*len(results)),
                     changed=round(edits*len(results)),delta=u)
            history.append(row)
            if score<best:
                best=score;best_model=copy.deepcopy(model);meta['selected']=ep+1
            if (ep+1)%3==0 or ep==0:
                print(ep+1,'validation',round(score,6),'brier',round(brier,5),
                      'net on sampled decisions',row['recovered']-row['lost'],round(u,6),flush=True)
    export(dest/'net.bin',best_model,mean,scale)
    meta.update(weights=sha(dest/'net.bin'),history=history)
    (dest/'fit.json').write_text(json.dumps(meta,indent=2,sort_keys=True)+'\n',newline='\n')
    print('selected',meta['selected'],'time',round(perf_counter()-start,1),meta['weights'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--rollouts',default='branches')
    p.add_argument('--samples',default='features')
    p.add_argument('--encoder',default='encode1')
    p.add_argument('--limit',type=int,default=19200)
    p.add_argument('--seed',type=int,default=7231902)
    p.add_argument('--epochs',type=int,default=27)
    p.add_argument('--lr',type=float,default=.003)
    p.add_argument('--paired',type=float,default=4.)
    p.add_argument('--margin',type=float,default=.025)
    p.add_argument('--batch',type=int,default=512)
    fit(p.parse_args())
