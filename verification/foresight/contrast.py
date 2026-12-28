"""Predict the paired gain and the paired risk of each deviation from the proposal.
Training uses only sibling rollouts in a single synthetic state. No frame from a
held-out deal is used for normalization, gradient updates or sibling selection.
"""
import argparse
import copy
import math
import json
from pathlib import Path
from time import perf_counter
import torch
from torch import nn
import torch.nn.functional as F
from fit import records,MAX,WIDTH,D
from foundation import WORK,sha,sys,subprocess

class Difference(nn.Module):
    def __init__(self,drop):
        super().__init__()
        self.encode=nn.Sequential(nn.Linear(WIDTH,192),nn.SiLU(),nn.Linear(192,96),nn.SiLU())
        self.compare=nn.Sequential(nn.Linear(96*4,128),nn.SiLU(),nn.Dropout(drop),nn.Linear(128,64),
                                   nn.SiLU(),nn.Dropout(drop),nn.Linear(64,16))

    def forward(self,x,flip=False):
        emb=self.encode(x)
        anchor=emb[:,:1].expand_as(emb)
        # Swap both orientations without evaluating the shared encoder twice.
        if flip:emb,anchor=anchor,emb
        return self.compare(torch.cat((emb,anchor,emb-anchor,(emb-anchor).abs()),-1))


def labels(t):
    a,rank,before,one,three,six,nine,g,left,steps,stock,spent,reason,faces,bright,hit=t.T
    win=(left==0).float()
    return torch.stack([win,torch.exp(-left/10),g/(g+left).clamp(min=1),torch.maximum(win,(g>=9).float()),
                        torch.maximum(win,(g>=3).float()),torch.maximum(win,(g>=1).float()),
                        torch.exp(-left/25),torch.minimum(before,torch.full_like(before,5.))*.2],dim=1)


def export(path,net,mean,scale):
    arrays=[mean,scale]
    for block in [net.encode,net.compare]:
        for layer in block:
            if isinstance(layer,nn.Linear):arrays.extend([layer.weight.T,layer.bias])
    with path.open('xb') as f:
        for t in arrays:f.write(t.detach().cpu().numpy().astype('<f4').tobytes())


def train(args):
    assert __debug__ and sys.platform=='win32' and torch.cuda.is_available()
    assert all(s.isalnum() for s in (args.name,args.samples,args.encoder,args.rollouts))
    assert 0<args.limit<=19200 and args.limit%16==0
    dest=WORK/args.name
    dest.mkdir()
    started=perf_counter()
    torch.set_num_threads(1);torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32=True
    net=Difference(args.dropout).to(D)
    opt=torch.optim.AdamW(net.parameters(),lr=args.lr,weight_decay=.035,fused=True)
    x,t,fit,hold,meta=records(args)
    held=t[:,0]
    target=labels(t)
    sample=fit[torch.randperm(len(fit),device=D)[:90000]]
    rows=sample[:,0]+(torch.rand(len(sample),device=D)*sample[:,1]).long()
    st,mean=torch.std_mean(x[rows].float(),dim=0)
    scale=st.clamp(min=.15)
    for i in range(0,len(x),32768):
        part=x[i:i+32768]
        part.copy_(((part.float()-mean)/scale).clamp(-10,10))
    print('train / validation decisions',len(fit),len(hold),'arms',len(x),flush=True)
    meta.update(head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                args=vars(args),torch=str(torch.__version__),device=torch.cuda.get_device_name(),
                code=sha(Path(__file__)),loader=sha(Path(__file__).with_name('fit.py')),
                layout=[WIDTH,192,96,384,128,64,16],activation='SiLU')
    num=torch.arange(MAX,device=D)[None,:]
    w=torch.tensor([.65,.14,.04,.04,.03,.02,.08,0.],device=D)
    weights=torch.tensor([2.,1.,.75,.65,.5,.5,1.,.25],device=D)
    def calc(batch,update,flip=False):
        start,n=batch.T
        idx=(start[:,None]+num).clamp(max=len(t)-1)
        valid=(num<n[:,None])&(num>0)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            out=net(x[idx],flip).float()
        acts=held[idx]
        y=target[idx]
        delta=(y-y[:,:1])*(-1 if flip else 1)
        label=torch.cat([delta.relu(),(-delta).relu()],dim=-1)
        bce=F.binary_cross_entropy_with_logits(out,label,reduction='none')
        bce=((bce[:,:,:8]+bce[:,:,8:])*weights).sum(2)/weights.sum()
        pred=out.sigmoid()
        diff=pred[:,:,:8]-pred[:,:,8:]
        score=diff@w
        truth=delta@w
        error=(score-truth).square()+.20*(diff[:,:,0]-delta[:,:,0]).square()
        # Spend equal decision weight per slate, moderately emphasize rarer
        # item comparisons. Labels never select a slate.
        def avg(v):
            return (v*valid).sum(1)/(n-1)
        if update:
            weight=1+args.item*((acts < -24)|(acts>=1000)).float()
            return avg(weight*(bce+args.paired*error)).mean()
        take=score.masked_fill(~valid,-100).argmax(1)
        z=torch.arange(len(take),device=D)
        accept=score[z,take]>args.margin
        a=torch.where(accept,take,0)
        gain=delta[z,a,0]
        return torch.stack([avg(bce),avg(error),(gain>0).float(),(gain<0).float(),accept.float(),
                            truth[z,a],score[z,take],truth[z,take]],dim=1)
    best=float('inf');history=[]
    for epoch in range(args.epochs):
        net.train()
        opt.param_groups[0]['lr']=args.lr*min(1.,.65+epoch*.35)*(.08+.92*math.cos(math.pi*epoch/(2*args.epochs))**2)
        losses=[]
        for j,b in enumerate(fit[torch.randperm(len(fit),device=D)].split(args.batch)):
            opt.zero_grad(set_to_none=True)
            v=calc(b,True,flip=args.flip and ((j+epoch)%4==0))
            v.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),3.)
            opt.step()
            losses.append(v.detach())
        net.eval()
        with torch.no_grad():
            out=torch.cat([calc(b,False) for b in hold.split(args.batch)])
            ce,mse,up,down,edits,gain,pred,actual=out.mean(0).tolist()
            loss=float(torch.stack(losses).mean().item())
            score=mse+.045*ce
            assert math.isfinite(score) and math.isfinite(loss)
            row=dict(epoch=epoch+1,loss=loss,bce=ce,paired=mse,score=score,recovered=round(up*len(hold)),
                     lost=round(down*len(hold)),changed=round(edits*len(hold)),gain=gain,pred=pred,actual=actual)
            history.append(row)
            if score<best:
                best=score;saved=copy.deepcopy(net);meta['selected']=epoch+1
            if (epoch+1)%3==0 or epoch==0:
                print(epoch+1,round(score,6),'deviations',row['changed'],'up/down',row['recovered'],row['lost'],
                      'utility change',round(gain,6),flush=True)
    export(dest/'net.bin',saved,mean,scale)
    meta.update(weights=sha(dest/'net.bin'),history=history)
    (dest/'fit.json').write_text(json.dumps(meta,indent=2,sort_keys=True)+'\n',newline='\n')
    print('selected',meta['selected'],'time',round(perf_counter()-started,1),meta['weights'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--rollouts',default='branches')
    p.add_argument('--samples',default='features')
    p.add_argument('--encoder',default='encode1')
    p.add_argument('--limit',type=int,default=19200)
    p.add_argument('--seed',type=int,default=2517011)
    p.add_argument('--epochs',type=int,default=24)
    p.add_argument('--lr',type=float,default=.0025)
    p.add_argument('--paired',type=float,default=2.)
    p.add_argument('--item',type=float,default=.8)
    p.add_argument('--margin',type=float,default=.02)
    p.add_argument('--batch',type=int,default=512)
    p.add_argument('--dropout',type=float,default=.15)
    p.add_argument('--flip',action='store_true')
    train(p.parse_args())
