"""Fit matched action comparisons at multiple horizons.

For each independent simulation, an offset uniform within each block samples
a clock tick. Intervene on one chosen action only, then retain the public
teacher in every branch. The player gets 320 public features for each
action, never the grouping id, true remaining count, outcome or reveal.
"""
import argparse
import csv
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

DEVICE='cuda'
WIDTH=5
DIM=320
HORIZONS=(6,15,33,66)


def signature(file):
    with file.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


class Data:
    def __init__(self,base,games,shards):
        self.base=base
        n=0
        with (base/'cases.csv').open() as f:
            reader=csv.DictReader(f)
            rows=[]
            for i in range(games):
                r=next(reader)
                assert int(r['case'])==i
                n+=int(r['sites'])
                rows.append([int(r[k]) for k in ['n','steps','sites','win','mixed']])
        game=np.asarray(rows)
        sites=np.memmap(base/'sites',mode='c',dtype='<i4',shape=(n,38))
        ids=sites[:,0].copy()
        assert np.array_equal(np.bincount(ids,minlength=games),game[:,2])
        assert (np.diff(ids)>=0).all()
        outcomes=sites[:,8:].reshape(n,WIDTH,6)
        clock=sites[:,1].copy()
        index=np.arange(WIDTH)[None]
        mask=index<sites[:,3,None]
        assert np.array_equal(outcomes[:,:,0]>=0,mask)
        assert (outcomes[:,:,0]>=np.broadcast_to(index,mask.shape))[mask].all()
        assert (mask.sum(1)>=2).all()
        assert (outcomes[:,0,3]==game[ids,1]).all()
        left=outcomes[:,:,3]-clock[:,None]
        assert (left[mask]>0).all()
        won=outcomes[:,:,3]==game[ids,0,None]
        contrast=mask&(won!=won[:,0,None])
        assert int(contrast.any(1).sum())==int(game[:,4].sum())
        success=np.stack([won|(left>h) for h in HORIZONS]+[won],axis=2)
        # Ordered outcomes L/L, L/W, W/L and W/W for anchor and alternative.
        self.y=torch.from_numpy(success[:,0,None].astype('int64')*2+success[:,1:])
        self.mask=torch.from_numpy(mask[:,1:].copy())
        self.same=torch.from_numpy(outcomes[:,1:,5].copy()>=0)
        self.games=torch.from_numpy(ids)
        self.goals=torch.from_numpy(game[:,3])
        self.total=games
        self.parts=[]
        done=0
        for filename in shards:
            size=filename.stat().st_size
            assert not size%(WIDTH*DIM*2)
            x=np.memmap(filename,mode='c',dtype='<f2').reshape(-1,WIDTH,DIM)
            take=min(n-done,len(x))
            if take<=0:break
            ok=x[:take,0,224]==1
            assert np.all((x[:take,0,224]==0)|ok)
            active=(x[:take,:,229]>0)|(x[:take,:,230]!=0)
            assert np.array_equal(active,ok[:,None]&mask[done:done+take])
            # Exclude unsupported (>64 visible) views; no decision change.
            self.mask[done:done+take]&=torch.from_numpy(ok[:,None])
            self.parts.append((done,take,torch.from_numpy(x)))
            done+=take
        assert done==n
        self.n=n
        self.info=dict(games=games,positions=n,options=int(self.mask.sum()),supported=int(self.mask.any(1).sum()),
                      mixed=int(contrast.any(1).sum()),source=base.as_posix(),seed=json.loads((base/'params.json').read_text())['seed'],
                      labels=hashlib.sha256(sites).hexdigest(),features={f.name:signature(f) for f in shards})

    def batches(self,batch,shuffle=None,device=DEVICE):
        blocks=[]
        for offset,n,buf in self.parts:
            for i in range(0,n,batch*16):blocks.append((offset,i,min(i+batch*16,n),buf))
        if shuffle is not None:shuffle.shuffle(blocks)
        for offset,start,end,buf in blocks:
            rng=np.arange(start,end)
            if shuffle is not None:shuffle.shuffle(rng)
            for h in range(0,len(rng),batch):
                j=torch.from_numpy(rng[h:h+batch])
                f=j+offset
                yield f,buf[j].to(device).float(),self.mask[f].to(device),self.y[f].to(device),self.same[f].to(device)


class Contrast(nn.Module):
    def __init__(self):
        super().__init__()
        self.features=nn.Linear(DIM,64)
        self.combine=nn.Linear(256,64)
        self.compare=nn.Linear(64,64)
        self.head=nn.Linear(64,21)

    def forward(self,x):
        a=F.silu(self.features(x.clamp(-8,8)))
        left=a[:,0,None].expand(-1,a.size(1)-1,-1)
        right=a[:,1:]
        pairs=torch.cat((left,right,(left-right).abs(),left*right),2)
        h=F.silu(self.combine(pairs))
        return self.head(F.silu(self.compare(h))).float()


def export(net,dest):
    with dest.open('xb') as f:
        f.write(b'CX01')
        for layer in (net.features,net.combine,net.compare,net.head):
            for w in (layer.weight.T,layer.bias):
                a=np.ascontiguousarray(w.detach().cpu().numpy(),dtype='<f4')
                if not np.isfinite(a).all():raise ValueError('nonfinite weight')
                a.tofile(f)
    return signature(dest)


def loss(model,sample,a):
    _,x,mask,y,same=sample
    with torch.autocast(DEVICE,dtype=torch.bfloat16):
        if a.ablate:x[:,:,256:]=0
        z=model(x)
    other=z[:,:,:20].reshape(*y.shape,4)
    terms=-F.log_softmax(other,-1).gather(3,y.unsqueeze(3)).squeeze(3)
    # Equal emphasis on positive and negative changes keeps their ordering.
    swing=((y==1)|(y==2)).float()
    weighted=terms*(1.+(a.boost-1.)*swing)
    each=weighted[:,:,4]*a.outcome+weighted[:,:,:4].mean(2)
    each=each+a.join*F.binary_cross_entropy_with_logits(z[:,:,20],same.float(),reduction='none')
    total=(each*mask).sum()/mask.sum().clamp_min(1)
    if a.direction:
        # E[alternative - anchor] = P(disagree) * (2 P(rescue|disagree)-1).
        # Estimate the second factor directly, conditioning only on training
        # labels in the objective. Keep the unconditional loss for scale.
        selected=swing*mask.unsqueeze(2)
        pair=F.binary_cross_entropy_with_logits(other[:,:,:,1]-other[:,:,:,2],(y==1).float(),reduction='none')
        direction=(pair*selected).sum((0,1))/selected.sum((0,1)).clamp_min(1)
        total=total+a.direction*(direction[4]+.5*direction[:4].mean())
    return total

def utility(z):
    p=z[:,:,:20].view(*z.shape[:2],5,4).softmax(-1)
    gain=p[:,:,:,1]-p[:,:,:,2]
    result={
        'terminal':gain[:,:,4],
        'short':gain[:,:,:2].mean(2),
        'long':gain[:,:,2:].mean(2),
        'blend':.5*gain[:,:,4]+.125*gain[:,:,:4].sum(2),
        'odds':p[:,:,4,1]/(p[:,:,4,1]+p[:,:,4,2]).clamp_min(1.e-8)-.5
    }
    return result


@torch.no_grad()
def check(data,model,batch):
    model.eval()
    allscores=[];contrast=torch.zeros((),device=DEVICE);valid=0
    for _,x,mask,y,same in data.batches(batch):
        z=model(x)
        contrast+=(-F.log_softmax(z[:,:,16:20],2).gather(2,y[:,:,-1,None]).squeeze(2)*mask).sum()
        valid+=mask.sum()
        allscores.append(z.cpu())
    z=torch.cat(allscores)
    assert torch.isfinite(z).all()
    output={'loss':round((contrast/valid).item(),7)}
    ends=data.y[:,:,-1]
    for mode,score in utility(z).items():
        for cut in (0,.01,.03,.075):
            # Field tests use the first four, including the original.
            s=score[:,:3].masked_fill(~data.mask[:,:3],-1.e7)
            values,which=s.max(1)
            status=ends.gather(1,which[:,None]).squeeze(1)
            switched=values>cut
            gain=switched&(status==1)
            cost=switched&(status==2)
            plus=torch.unique(data.games[gain]).numel()
            minus=torch.unique(data.games[cost]).numel()
            output[f'{mode}-{cut}']=dict(switched=int(switched.sum()),help=int(gain.sum()),harm=int(cost.sum()),
                                           net=int(gain.sum()-cost.sum()),unique_help=plus,unique_harm=minus)
    return output


def main(a):
    torch.set_num_threads(3)
    torch.manual_seed(a.seed)
    gen=np.random.default_rng(a.seed)
    torch.backends.cuda.matmul.allow_tf32=True
    train=Data(a.train,a.games,a.shards)
    test=Data(a.test,a.check,[a.test/'features'])
    assert train.info['seed']!=test.info['seed']
    model=Contrast().cuda()
    if a.init:model.load_state_dict(torch.load(a.init,weights_only=True))
    if a.ablate:
        with torch.no_grad():model.features.weight[:,256:].zero_()
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.01,eps=1.e-5,fused=True)
    a.out.mkdir(exist_ok=False,parents=True)
    info=dict(train=train.info,validation=test.info,args=vars(a),torch=torch.__version__,device=torch.cuda.get_device_name())
    (a.out/'args.json').write_text(json.dumps(info,indent=2,default=str)+'\n')
    print(info,flush=True)
    report=[]
    for k in range(1,a.epochs+1):
        opt.param_groups[0]['lr']=a.lr*(.2+.8*math.cos(math.pi*.5*(k-1)/a.epochs))
        model.train()
        total=torch.zeros((),device=DEVICE);seen=0
        for sample in train.batches(a.batch,gen):
            error=loss(model,sample,a)
            opt.zero_grad(set_to_none=True)
            error.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            seen+=1;total+=error.detach()
        metrics=check(test,model,a.batch)
        prefix=a.out/f'switch-{k}'
        torch.save(model.state_dict(),prefix.with_suffix('.pt'))
        digest=export(model,prefix.with_suffix('.bin'))
        report.append(dict(epoch=k,fit=round((total/seen).item(),7),scores=metrics,sha=digest))
        (a.out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        print(k,round((total/seen).item(),6),metrics['loss'],metrics['terminal-0'],metrics['blend-0.03'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('shards',type=Path,nargs='+')
    p.add_argument('--train',default=Path('out/study/duals-train'),type=Path)
    p.add_argument('--test',default=Path('out/study/duals-check'),type=Path)
    p.add_argument('--games',default=8192,type=int)
    p.add_argument('--check',default=4096,type=int)
    p.add_argument('--lr',default=.00175,type=float)
    p.add_argument('--epochs',default=8,type=int)
    p.add_argument('--batch',default=1024,type=int)
    p.add_argument('--seed',default=19028471,type=int)
    p.add_argument('--boost',default=3.,type=float)
    p.add_argument('--outcome',default=1.2,type=float)
    p.add_argument('--join',default=.35,type=float)
    p.add_argument('--init',type=Path)
    p.add_argument('--ablate',action='store_true')
    p.add_argument('--direction',type=float,default=0.)
    main(p.parse_args())
