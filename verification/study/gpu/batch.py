"""Choose how many already visible, admissible taps to send before looking.

Target classes describe the outcome of a WHOLE prefix, followed by a
single-step continuation. Scores at k never use later projected rows.
Full trajectories, sizes and teacher decisions are training labels only.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from pause import sha

DT=np.dtype([('meta','<i4',(9,)),('features','<f2',(128,))])
assert DT.itemsize==292
D='cuda'
M=5


class Plans:
    def __init__(self,folder):
        self.report=s=json.loads((folder/'report.json').read_text())
        for f,v in s['files'].items():assert sha(folder/f)==v
        self.settings=json.loads((folder/'setup.json').read_text())
        a=self.settings['parameters']
        n=a['games']
        with (folder/'batch/cases.csv').open()as f:
            records=list(csv.DictReader(f))
        assert [int(r['case'])for r in records]==list(range(n))
        def field(key):return np.array([int(r[key])for r in records])
        info=folder/'batch/records'
        raw=np.memmap(info,mode='c',dtype=DT)
        assert len(raw)==s['rows']==int(field('rows').sum())
        game,start,k,size,steps,teacher,join,div,identity=raw['meta'].T
        assert np.array_equal(size,field('n')[game])
        assert np.array_equal(teacher,field('steps')[game])
        assert ((2<=k)&(k<=M+1)&(start>=0)&(start<teacher)&(start+k<=steps)&(steps<=size)).all()
        assert ((join==-1)|((join>=start+k)&(join<=teacher)&(steps==teacher))).all()
        assert ((div==0)|((div>=2)&(div<=k))).all()
        assert np.all((identity==1)==((join==start+k)|((start+k==size)&(teacher==size))))
        assert np.all((identity==0)|(identity==1))
        # All prefixes for each offer must occur in order, including those
        # after a disagreement. No prefix is selected based on its label.
        roots=np.flatnonzero(k==2)
        lengths=np.diff(np.r_[roots,len(k)])
        assert roots[0]==0 and np.all((lengths>0)&(lengths<=M))
        assert np.all(np.diff(game[roots].astype(np.int64)*1024+start[roots])>0)
        assert np.array_equal(np.repeat(game[roots],lengths),game)
        assert np.array_equal(np.repeat(start[roots],lengths),start)
        assert np.array_equal(k-2,np.arange(len(k))-np.repeat(roots,lengths))
        same=(k[1:]>2)&(div[:-1]!=0)
        assert (div[1:][same]==div[:-1][same]).all()
        def total(mask,key):
            assert np.array_equal(np.bincount(game[mask],minlength=n),field(key))
            assert int(mask.sum())==s[key]
        up=(steps==size)&(teacher<size)
        down=(teacher==size)&(steps<size)
        total(k==2,'plans');total(k>=2,'rows');total(join>=0,'joined')
        total(identity>0,'immediate');total(div>0,'disagreements')
        total(up,'gain');total(down,'loss')
        y=np.select([identity>0,(join>=0)&(join-start-k<=6),join>=0,down,up],
                    [0,1,2,4,5],default=3).astype('int64')
        assert (y[up]==5).all() and (y[down]==4).all()
        self.plan_game=game[roots]
        self.x=torch.from_numpy(raw['features'])
        self.y=torch.from_numpy(y)
        self.first=torch.from_numpy(roots)
        self.length=torch.from_numpy(lengths)
        self.count=len(roots)
        self.totals=np.bincount(y,minlength=6).tolist()
        self.games=n
        self.age=torch.arange(M)
        self.input=info.as_posix()

    def batches(self,batch,rng=None):
        order=list(range(0,self.count,16*batch))
        if rng is not None:rng.shuffle(order)
        for offset in order:
            sl=np.arange(offset,min(offset+16*batch,self.count))
            if rng is not None:rng.shuffle(sl)
            for seed in range(0,len(sl),batch):
                group=torch.from_numpy(sl[seed:seed+batch])
                keep=self.age[None,:]<self.length[group,None]
                ix=(self.first[group,None]+self.age[None,:]).masked_fill(~keep,0)
                x=self.x[ix].to(D).float().masked_fill(~keep.to(D).unsqueeze(2),0)
                y=self.y[ix].masked_fill(~keep,-1).to(D)
                yield x,y


class Horizon(nn.Module):
    def __init__(self,history=True):
        super().__init__()
        self.proj=nn.Linear(128,64)
        self.history=nn.Linear(64,64,bias=False)
        self.hidden=nn.Linear(64,64)
        self.logits=nn.Linear(64,5)
        if not history:
            with torch.no_grad():self.history.weight.zero_()
            self.history.requires_grad_(False)

    def forward(self,x):
        h=torch.zeros((len(x),64),device=x.device,dtype=x.dtype)
        values=[]
        for row in self.proj(x).unbind(1):
            h=F.silu(row+self.history(h))
            values.append(h)
        return F.pad(self.logits(F.silu(self.hidden(torch.stack(values,1)))),(1,0))


def export(net,dest):
    with dest.open('xb')as f:
        f.write(b'BT01')
        for layer in [net.proj,net.history,net.hidden,net.logits]:
            for u in [layer.weight.T,layer.bias]:
                if u is None:continue
                v=np.ascontiguousarray(u.detach().cpu().numpy(),dtype='<f4')
                assert np.isfinite(v).all()
                v.tofile(f)
    assert dest.stat().st_size==4+4*(128*64+64+64*64+64*64+64+64*5+5)
    return sha(dest)


def select(p,valid,credit,rebate,penalty=0.):
    # p contains mutually exclusive outcome probabilities, including P(lose)
    # and P(save). Scoring each length independently permits nonmonotone risk.
    cost=p[:,:,4]-rebate*p[:,:,5]+penalty*p[:,:,3:].sum(-1)
    values=credit*torch.arange(1,M+1)-cost
    return F.pad(values.masked_fill(~valid,-torch.inf),(1,0)).argmax(1)


@torch.no_grad()
def evaluate(net,data,batch):
    net.eval()
    values=[];truth=[]
    for x,y in data.batches(batch):
        values.append(net(x).cpu());truth.append(y.cpu())
    z=torch.cat(values);y=torch.cat(truth);valid=y>=0
    assert z.isfinite().all() and valid.sum()==len(data.y)
    ce=F.cross_entropy(z[valid],y[valid]).item()
    p=z.softmax(2)
    output=[]
    for k in range(M):
        mask=valid[:,k]
        output.append(dict(length=k+2,offered=int(mask.sum()),
                    estimated=p[mask,k].sum(0).tolist(),observed=torch.bincount(y[mask,k],minlength=6).tolist()))
    summary=[]
    def score(name,pick):
        assert torch.all(pick<=data.length)
        tag=F.pad(y,(1,0)).gather(1,pick[:,None]).squeeze(1)
        assert tag.min()>=0
        outcome=torch.bincount(tag,minlength=6).tolist()
        order=np.flatnonzero(pick.numpy()>0)
        game=data.plan_game[order]
        # Only the first departure from single-step observations can be
        # priced as a whole-game intervention with this teacher dataset.
        idx=order[np.r_[True,game[1:]!=game[:-1]]] if len(order) else order
        first=torch.bincount(tag[idx],minlength=6).tolist()
        summary.append(dict(rule=name,extra=int(pick.sum()),sent=int((pick>0).sum()),
                            decisions=outcome,games=len(idx),first=first,net=first[5]-first[4]))
    score('maximum',data.length)
    for rebate in [0.,.5,1.]:
        for credit in [50,100,200,350,500,800,1500,2500,5000,10000]:
            score(f'pay{credit}r{int(100*rebate)}',select(p,valid,credit*1.e-6,rebate))
    return dict(cross_entropy=ce,outcomes=output,proposals=summary)


def self_test():
    torch.manual_seed(462041)
    x=torch.randn(256,M,128)
    net=Horizon().eval()
    z=net(x)
    for n in range(1,M):
        copy=x.clone()
        copy[:,n:]=torch.randn_like(copy[:,n:])*20
        assert torch.equal(z[:,:n],net(copy)[:,:n])
    p=z.detach().softmax(2)
    valid=torch.arange(M)<torch.randint(1,M+1,(256,1))
    for rebate in [0.,.5,1.]:
        for credit in [.0001,.002,.02,.1]:
            lengths=select(p,valid,credit,rebate)
            for i,h in enumerate(valid.sum(1).tolist()):
                direct=[0.]+[(j+1)*credit-float(p[i,j,4])+rebate*float(p[i,j,5])for j in range(h)]
                assert int(lengths[i])==int(np.argmax(direct))
    print('1024 future replacements and 3072 prefix choices verified',flush=True)


def train(a):
    if a.out.exists():raise ValueError('Select a fresh folder')
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32=False
    rng=np.random.default_rng(a.seed)
    train=Plans(a.train);check=Plans(a.check)
    te,ve=[d.settings for d in (train,check)]
    assert all(te[k]==ve[k] for k in ['weights','exe','code','expo'])
    t,v=te['parameters'],ve['parameters']
    assert t['seed']+train.games<=v['seed'] or v['seed']+check.games<=t['seed']
    a.out.mkdir(parents=True)
    setup=dict(options=vars(a),train=train.report,check=check.report,train_classes=train.totals,
               check_classes=check.totals,source=sha(Path(__file__)),torch=torch.__version__)
    (a.out/'args.json').write_text(json.dumps(setup,indent=2,default=str)+'\n')
    print('classes',train.totals,check.totals,flush=True)
    model=Horizon(not a.plain).to(D)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.004,fused=True)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.epochs,eta_min=.1*a.lr)
    result=[]
    for epoch in range(1,a.epochs+1):
        model.train()
        total=torch.zeros((),device=D)
        for x,y in train.batches(a.batch,rng):
            opt.zero_grad(set_to_none=True)
            loss=F.cross_entropy(model(x).flatten(0,1),y.flatten(),ignore_index=-1,reduction='sum')
            (loss/(len(y)*2)).backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            total+=loss.detach()
        scheduler.step()
        if epoch%2 and epoch!=a.epochs:continue
        report=evaluate(model,check,a.batch)
        report.update(epoch=epoch,loss=total.item()/len(train.y))
        torch.save(model.state_dict(),a.out/f'batch-{epoch}.pt')
        report['weights']=export(model,a.out/f'batch-{epoch}.bin')
        result.append(report)
        print(epoch,round(report['loss'],5),round(report['cross_entropy'],5),flush=True)
        (a.out/'report.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    if not __debug__:raise ValueError('Assertions required')
    torch.set_num_threads(2)
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path,nargs='?')
    p.add_argument('--check',type=Path)
    p.add_argument('--train',type=Path)
    p.add_argument('--epochs',type=int,default=14)
    p.add_argument('--lr',type=float,default=.002)
    p.add_argument('--seed',type=int,default=38075449)
    p.add_argument('--batch',type=int,default=2048)
    p.add_argument('--plain',action='store_true')
    p.add_argument('--test',action='store_true')
    a=p.parse_args()
    if a.test:self_test()
    else:train(a)
