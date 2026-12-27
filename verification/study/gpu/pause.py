"""Learn the risk of continuing a partially observed public plan.

Every sample contains a public projection made before the next observation.
Only stop a plan early. A re-observation will use the ordinary greedy player.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

DEVICE='cuda'
DT=np.dtype([('meta','<i4',(9,)),('features','<f2',(128,))])
assert DT.itemsize==292


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


class Data:
    def __init__(self,path,teacher,limit=None):
        meta=json.loads((path/'params.json').read_text())
        full=json.loads((teacher/'params.json').read_text())
        if full['seed']!=meta['seed']:raise ValueError('Teacher mismatch')
        n=limit or meta['games']
        require=('n','path','steps','win','case')
        with (path/'cases.csv').open() as a,(teacher/'cases.csv').open() as b:
            q=csv.DictReader(a);w=csv.DictReader(b)
            grid=[]
            for i in range(n):
                x,y=next(q),next(w)
                assert int(x['case'])==i and all(x[k]==y[k] for k in require)
                grid.append([int(x[k]) for k in ('n','win','rows','changed','rejoined','gain','cost')])
        g=np.array(grid)
        size=g[:,2].sum()
        file=path/'records'
        if limit is None:assert file.stat().st_size==size*DT.itemsize
        data=np.memmap(file,mode='c',dtype=DT,shape=(size,))
        game,at,depth,alt,ref,join,left,won,other=data['meta'].T
        assert (np.diff(game)>=0).all() and (game>=0).all() and np.array_equal(np.bincount(game,minlength=n),g[:,2])
        assert np.array_equal(won,g[game,1]) and np.array_equal(g[game,0]-at,left)
        assert (depth>=1).all() and (depth<=5).all() and (at>=depth).all() and (left>=1).all()
        changed=alt!=ref
        back=changed&(join>0)
        gain=(other>won);loss=(won>other)
        for k,mask in enumerate((changed,back,gain,loss)):
            assert np.array_equal(np.bincount(game[mask],minlength=n),g[:,3+k])
        assert np.all((join==-1)|(join>at)) and not np.any((join>0)&(won!=other))
        assert not np.any((~changed)&(join!=at+1))
        y=np.select([~changed,back&(join-at<=6),back,loss,gain],[0,1,2,4,5],default=3)
        self.x=torch.from_numpy(data['features'])
        self.y=torch.from_numpy(np.ascontiguousarray(y,dtype='int64'))
        self.game=game
        self.depth=depth
        self.n=int(size)
        self.info=dict(seed=meta['seed'],rate=meta['rate'],deals=n,count=self.n,verified=int(meta['verify']),
                       path=path.as_posix(),data=hashlib.sha256(data).hexdigest(),
                       outcomes=np.bincount(y,minlength=6).tolist(),wins=int(g[:,1].sum()))

    def batches(self,batch,rng=None):
        ranges=list(range(0,self.n,16*batch))
        if rng is not None:rng.shuffle(ranges)
        for h in ranges:
            index=np.arange(h,min(h+16*batch,self.n))
            if rng is not None:rng.shuffle(index)
            for i in range(0,len(index),batch):
                ids=torch.from_numpy(index[i:i+batch])
                yield self.x[ids].to(DEVICE).float(),self.y[ids].to(DEVICE)


def model():
    return nn.Sequential(nn.Linear(128,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,5))


def logits(net,x):
    return F.pad(net(x).float(),(1,0))


def scores(z):
    p=z.softmax(1)
    return torch.stack((p[:,1:].sum(1),p[:,2:].sum(1),p[:,3:].sum(1),p[:,4],p[:,5]),1)


@torch.no_grad()
def validate(net,data,batch):
    net.eval()
    z=torch.cat([logits(net,x).cpu() for x,y in data.batches(batch)])
    s=scores(z)
    y=data.y
    truth=torch.stack([y>0,y>=2,y>=3,y==4,y==5],1)
    assert torch.isfinite(s).all()
    loss=F.cross_entropy(z,y).item()
    report={}
    for j in range(5):
        p=s[:,j];q=truth[:,j].float()
        order=p.argsort()
        groups=[]
        for a in (.1,.25,.5,.75,.9,1.):
            ids=order[:int(len(p)*a)]
            groups.append([len(ids),round(float(p[ids].sum()),2),int(q[ids].sum()),
                           int(truth[ids,3].sum()),int(truth[ids,4].sum())])
        report[j]=dict(mse=round(float((p-q).square().mean()),8),
                       baseline=round(float(q.var(unbiased=False)),8),
                       logloss=round(float(F.binary_cross_entropy(p,q)),8),
                       accepted=groups)
    return dict(loss=round(loss,8),scores=report)


def export(net,dest):
    with dest.open('xb') as f:
        f.write(b'PS01')
        for layer in net:
            if not isinstance(layer,nn.Linear):continue
            for w in (layer.weight.T,layer.bias):
                a=np.ascontiguousarray(w.detach().cpu().numpy(),dtype='<f4')
                assert np.isfinite(a).all()
                a.tofile(f)
    return sha(dest)


def main(a):
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32=False
    rng=np.random.default_rng(a.seed)
    train=Data(a.train,a.reference,a.games)
    test=Data(a.test,a.check,a.eval_games)
    assert train.info['seed']+train.info['deals']<=test.info['seed'] or test.info['seed']+test.info['deals']<=train.info['seed']
    a.out.mkdir(exist_ok=False,parents=True)
    setup=dict(parameters=vars(a),train=train.info,test=test.info)
    (a.out/'args.json').write_text(json.dumps(setup,indent=2,default=str))
    print(train.info,test.info,flush=True)
    net=model().to(DEVICE)
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,fused=True,weight_decay=.002)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.epochs,eta_min=.1*a.lr)
    history=[]
    for i in range(1,a.epochs+1):
        net.train()
        total=torch.zeros((),device=DEVICE)
        for X,Y in train.batches(a.batch,rng):
            opt.zero_grad(set_to_none=True)
            loss=F.cross_entropy(logits(net,X),Y)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            total+=loss.detach()*len(X)
        scheduler.step()
        if i%2 and i!=a.epochs:continue
        report=validate(net,test,a.batch)
        report.update(epoch=i,train=round(float(total)/train.n,8))
        torch.save(net.state_dict(),a.out/f'pause-{i}.pt')
        report['weights']=export(net,a.out/f'pause-{i}.bin')
        print(i,report['train'],report['loss'],report['scores'][0]['accepted'][2],
              report['scores'][3]['accepted'][2],flush=True)
        history.append(report)
        (a.out/'report.json').write_text(json.dumps(history,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--train',type=Path,default=Path('out/study/lag-train'))
    p.add_argument('--test',type=Path,default=Path('out/study/lag-check'))
    p.add_argument('--reference',type=Path,default=Path('out/study/duals-train'))
    p.add_argument('--check',type=Path,default=Path('out/study/duals-check'))
    p.add_argument('--games',type=int)
    p.add_argument('--eval-games',type=int)
    p.add_argument('--epochs',type=int,default=12)
    p.add_argument('--seed',type=int,default=715343006)
    p.add_argument('--batch',type=int,default=4096)
    p.add_argument('--lr',type=float,default=.003)
    main(p.parse_args())
