"""Learn within-position continuation differences, using only public input.

Rows of different observations are never paired. Predictions for the exact
oracle are trained only if every contender has a proved status. Empirical
terminal outcomes use the deterministic baseline on the same synthetic board.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from risk import Policy,export,center


class Counterfactual:
    def __init__(self,path,limit):
        # A producer flushes complete games in ascending order. This permits a
        # fixed prefix to be frozen without stopping the larger collection.
        files=[path/x for x in ('positions','choices','cases.csv')]
        with files[2].open() as f:
            it=csv.DictReader(f)
            outcomes=np.empty(limit,dtype=np.int8)
            for game in range(limit):
                line=next(it)
                assert int(line['case'])==game
                outcomes[game]=int(line['win'])
        pos=np.memmap(files[0],mode='r',dtype='<i4',shape=(files[0].stat().st_size//32,8))
        self.n=int(np.searchsorted(pos[:,0],limit))
        self.pos=pos[:self.n].copy()
        assert not np.any(self.pos[:,0]>=limit) and (np.diff(self.pos[:,0])>=0).all()
        self.sizes=self.pos[:,2].astype('int64')
        self.starts=self.sizes.cumsum()-self.sizes
        assert self.sizes.min()>=2 and self.sizes.max()<=64
        self.data=np.memmap(files[1],mode='c',dtype='<i2',shape=(int(self.sizes.sum()),262))
        known=self.data[:,0].astype('int32')//8
        tie=known==self.pos[:,3].repeat(self.sizes)
        assert tie[self.starts+self.pos[:,4]].all()
        assert (np.add.reduceat(tie.astype('int32'),self.starts)>=2).all()
        wins=self.data[:,4].astype('int32')
        exact=self.data[:,1].astype('int32')
        assert ((wins[tie]==0)|(wins[tie]==1)).all() and (self.data[tie,5]==1).all()
        assert (exact[wins==1]==1).all() and (wins[~tie]==-1).all()
        hi=np.maximum.reduceat(wins,self.starts)
        lo=np.minimum.reduceat(np.where(tie,wins,2),self.starts)
        unknown=np.maximum.reduceat((tie&(exact<0)).astype('int32'),self.starts)
        actual=outcomes[self.pos[:,0]]
        chosen=wins[self.starts+self.pos[:,7]]
        assert ((chosen==-1)|(chosen==actual)).all()
        self.info=dict(data=path.as_posix(),games=limit,positions=self.n,actions=len(known),trials=int(tie.sum()),
                       actual_repairable=int((hi>actual).sum()),actual_outside=int((chosen<0).sum()),
                       actual_games=int(np.unique(self.pos[hi>actual,0]).size),
                       distinct=int((hi!=lo).sum()),complete=int((1-unknown).sum()),
                       actual_different=int((self.pos[:,4]!=self.pos[:,7]).sum()),
                       repairable=int((hi>wins[self.starts+self.pos[:,4]]).sum()),
                       positions_sha=hashlib.sha256(self.pos).hexdigest(),choices_sha=hashlib.sha256(self.data).hexdigest())

    def batches(self,batch,random=None):
        pack=8*batch
        blocks=np.arange(0,self.n,pack)
        if random is not None:random.shuffle(blocks)
        for start in blocks:
            end=min(start+pack,self.n);offset=self.starts[start]
            sizes=self.sizes[start:end]
            data=torch.as_tensor(self.data[offset:offset+sizes.sum()],device='cuda')
            positions=torch.tensor(self.pos[start:end],device='cuda')
            first=torch.tensor(self.starts[start:end]-offset,device='cuda')
            order=torch.arange(end-start,device='cuda')
            if random is not None:order=order[torch.randperm(end-start,device='cuda')]
            columns=torch.arange(int(sizes.max()),device='cuda')
            for i in order.split(batch):
                mask=columns[None]<positions[i,2,None]
                idx=torch.where(mask,first[i,None]+columns,0)
                row=data[idx]
                x=row[:,:,6:].view(torch.float16).float().masked_fill_(~mask[:,:,None],0)
                yield x,mask,row[:,:,:6].long(),positions[i].long()


def targets(sample):
    x,mask,y,meta=sample
    level=meta[:,3,None]
    tie=mask&(y[:,:,0]//8==level)
    known=((y[:,:,1]>=0)|~tie).all(1,keepdim=True)
    won=y[:,:,4]==1
    # Reaching the end is a success even with fewer than h triples left.
    hit=y[:,:,2]
    truth=torch.stack((won|(hit>=level+1),won|(hit>=level+4),won,y[:,:,1]==1),2).float()
    return tie,truth,known


def step(model,sample,a):
    x,mask,y,meta=sample
    tie,truth,known=targets(sample)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        z=model(x,mask)
    weights=torch.cat((torch.ones_like(truth[:,:,:3]),known[:,None,:].expand_as(truth[:,:,3:])),dim=2)
    weights[:,:,3]*=a.proof
    aux=F.binary_cross_entropy_with_logits(z[:,:,:4],truth,reduction='none')
    absolute=(weights*aux).sum(2)/weights.sum(2)
    value=.45*truth[:,:,0]+.55*truth[:,:,1]+a.terminal*truth[:,:,2]
    value+=a.proof*known*truth[:,:,3]
    # A state where every choice wins or loses carries almost no information
    # about relative preference. It still calibrates the four absolute heads.
    swing=(value.masked_fill(~tie,-10).amax(1)-value.masked_fill(~tie,10).amin(1)).clamp(0,1)
    err=center(z[:,:,4]-value,tie)
    relative=err.square()*(.3+a.swing*swing[:,None])
    return ((relative+a.aux*absolute)*tie).sum(1).div(tie.sum(1)).mean()


@torch.no_grad()
def validate(model,dataset,batch):
    penalties=(0,5,15,45,100,240)
    total=torch.zeros(4,len(penalties),7,dtype=torch.float64,device='cuda')
    for sample in dataset.batches(batch):
        x,mask,y,meta=sample
        tie,truth,known=targets(sample)
        best=meta[:,4]
        z=model(x,mask)
        chance=z[:,:,:4].sigmoid()
        empirical=truth[:,:,2].bool()
        true_base=empirical.gather(1,best[:,None]).squeeze(1)
        for j,score in enumerate([z[:,:,4],chance[:,:,2],chance[:,:,3],chance.sum(2)]):
            for k,gain in enumerate(penalties):
                idx=(x[:,:,233]*5+gain*score).masked_fill(~tie,-1.e8).argmax(1) if gain else best
                choice=truth[torch.arange(len(x),device=x.device),idx].bool()
                good=choice[:,2]
                total[j,k]+=torch.stack((good.sum(),(good&~true_base).sum(),(true_base&~good).sum(),
                    (known[:,0]&~choice[:,3]).sum(),choice[:,0].sum(),choice[:,1].sum(),(idx!=best).sum()))
    result={}
    for name,mode in zip(('gap','win','certificate','blend'),total.tolist()):
        for g,metrics in zip(penalties,mode):
            result[f'{name}@{g}']=dict(zip(('win','new','lost','dead','one','four','changed'),map(int,metrics)))
    return result

def main(a):
    if a.train.resolve()==a.test.resolve():raise ValueError('use a separate validation set')
    torch.manual_seed(a.seed)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=True
    rng=np.random.default_rng(a.seed)
    train=Counterfactual(a.train,a.games)
    test=Counterfactual(a.test,a.check)
    config=dict(args=vars(a),train=train.info,test=test.info,torch=torch.__version__,
                hardware=torch.cuda.get_device_name())
    print(config,flush=True)
    a.out.mkdir(exist_ok=False,parents=True)
    (a.out/'args.json').write_text(json.dumps(config,indent=2,default=str))
    model=Policy().cuda()
    if a.init:
        model.load_state_dict(torch.load(a.init,map_location='cpu',weights_only=True))
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,eps=1.e-5,weight_decay=.001,fused=True)
    history=[]
    for epoch in range(1,a.epochs+1):
        opt.param_groups[0]['lr']=a.lr*(.1+.9*math.cos(.5*math.pi*(epoch-1)/a.epochs))
        running=torch.zeros((),device='cuda')
        for sample in train.batches(a.batch,rng):
            opt.zero_grad(set_to_none=True)
            loss=step(model,sample,a)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            running+=loss.detach()*len(sample[0])
        loss=float((running/train.n).item())
        if not math.isfinite(loss):raise ValueError('training diverged')
        scores=validate(model,test,a.batch)
        path=a.out/f'risk-{epoch}.pt'
        torch.save(model.state_dict(),path)
        digest=export(model,path.with_suffix('.bin'))
        history.append(dict(epoch=epoch,loss=loss,scores=scores,sha=digest))
        (a.out/'report.json').write_text(json.dumps(history,indent=2))
        print(epoch,round(loss,5),scores['gap@0'],scores['gap@45'],scores['win@45'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('out','train','test'):p.add_argument(name,type=Path)
    p.add_argument('--games',type=int,default=65536)
    p.add_argument('--check',type=int,default=4096)
    p.add_argument('--epochs',type=int,default=10)
    p.add_argument('--batch',type=int,default=768)
    p.add_argument('--seed',type=int,default=79511227)
    p.add_argument('--lr',type=float,default=.0018)
    p.add_argument('--proof',type=float,default=.6)
    p.add_argument('--terminal',type=float,default=1.)
    p.add_argument('--aux',type=float,default=.6)
    p.add_argument('--swing',type=float,default=1.7)
    p.add_argument('--init',type=Path)
    main(p.parse_args())
