"""Fit a public correction to the geometric fields of a projected observation.

No action targets or wins are needed. The targets are the geometry of the
synthetic training games. The exact labels of all face-down tiles are absent.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from transfer import Cases

FIELDS=[0,12,13,40,41,42,43,44,45,46,47,48,49,50,51,64,
        68,69,74,75,83,85,87,88,93,96,97,98,102,103,120,121]
LIMIT=[4,3,1,1,3,1,1,1,1.4,3,1,6,20,6,6,6,
       1,1,1,6,16,8,3,1,12,6,1,1,1,1,20,6]
SCALE=[1.1,2,.5,4,3,1,.5,.7,1.6,.5,.3,.65,.6,.3,.35,1.,
       .4,.6,1.5,.6,.22,.12,.5,.7,.2,.5,.5,.3,.5,.3,.2,.2]

class Estimator(nn.Module):
    def __init__(self):
        super().__init__()
        self.first=nn.Linear(192,64)
        self.local=nn.Linear(64,64)
        self.pool=nn.Linear(128,64,bias=False)
        self.out=nn.Linear(64,len(FIELDS))
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.register_buffer('index',torch.tensor(FIELDS))
        self.register_buffer('cap',torch.tensor(LIMIT))
    def forward(self,x,mask,clip=False):
        h=F.silu(self.first(x))*mask.unsqueeze(2)
        global_features=torch.cat((h.sum(1)*.0625,h.amax(1)),1)
        hidden=F.silu(self.local(h)+self.pool(global_features)[:,None])
        pred=x.index_select(2,self.index)+self.out(hidden)
        if clip:pred=pred.clamp(min=0).minimum(self.cap)
        return pred

def export(net,file):
    with file.open('xb') as f:
        f.write(b'HG01')
        np.array(FIELDS,dtype='<i4').tofile(f)
        np.array(LIMIT,dtype='<f4').tofile(f)
        for key in ['first.weight','first.bias','local.weight','local.bias',
                    'pool.weight','out.weight','out.bias']:
            p=net.state_dict()[key].detach().cpu().numpy()
            assert np.isfinite(p).all()
            np.ascontiguousarray(p.T,dtype='<f4').tofile(f)
    return hashlib.sha256(file.read_bytes()).hexdigest()

@torch.no_grad()
def verify(net,cases,batch):
    acc=torch.zeros(10,device='cuda',dtype=torch.float64)
    for x,y,mask in cases.batches(batch):
        err=(net(x,mask,True)-y.index_select(2,net.index)).abs()
        mae=err[:,:,4]*20
        acc+=torch.stack([mask.sum(),(mae*mask).sum(),(mae.square()*mask).sum(),((mae>8)*mask).sum(),
                          (err[:,:,3]*mask).sum(),(err[:,:,0]*mask).sum()*160,
                          (err[:,:,15]*mask).sum(),(err[:,:,8]*mask).sum(),
                          ((err[:,:,5]>.5)*mask).sum(),(err[:,:,1]*mask).sum()*20])
    t=(acc/acc[0]).tolist()
    return dict(height_mae=t[1],height_rmse=math.sqrt(t[2]),large=t[3],relative=t[4],
                left=t[5],fresh=t[6],load=t[7],highest=t[8],ceiling=t[9])

def main(a):
    tick=time.monotonic()
    torch.manual_seed(a.seed)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=True
    rng=np.random.default_rng(a.seed)
    fit=Cases(a.data,a.limit)
    test=Cases(a.test)
    if a.data.resolve()==a.test.resolve():raise ValueError('disjoint states required')
    a.out.mkdir(exist_ok=False,parents=True)
    config=dict(args=vars(a),train=fit.stats,test=test.stats,torch=torch.__version__,
                gpu=torch.cuda.get_device_name(),fields=FIELDS)
    print(config,flush=True)
    (a.out/'args.json').write_text(json.dumps(config,default=str,indent=2))
    net=Estimator().cuda()
    if a.init:net.load_state_dict(torch.load(a.init,map_location='cuda',weights_only=True))
    scale=torch.tensor(SCALE,device='cuda')
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.002,fused=True,eps=1.e-5)
    history=[]
    for epoch in range(a.epochs+1):
        if epoch>0:
            opt.param_groups[0]['lr']=a.lr*(.1+.9*math.cos(.5*math.pi*(epoch-1)/a.epochs))
            for x,y,mask in fit.batches(a.batch,rng):
                goal=y.index_select(2,net.index)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    pred=net(x,mask)
                    # Rare but large mistakes (a short stack mistaken for a
                    # high one) need both absolute and squared penalties.
                    diff=(pred-goal)*scale
                    err=(diff.square()+.01).sqrt()+.24*diff.square()
                    loss=(err.sum(2)*mask).sum()/mask.sum()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),4.)
                opt.step()
        if epoch%a.every==0 or epoch==a.epochs:
            result=verify(net,test,a.batch)
            if not all(map(math.isfinite,result.values())):raise RuntimeError(result)
            torch.save(net.state_dict(),a.out/f'height-{epoch}.pt')
            key=export(net,a.out/f'height-{epoch}.bin')
            result.update(epoch=epoch,seconds=round(time.monotonic()-tick,3),sha256=key)
            history.append(result)
            print(result,flush=True)
            (a.out/'report.json').write_text(json.dumps(history,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ['out','data','test']:p.add_argument(key,type=Path)
    p.add_argument('--seed',type=int,default=1748147)
    p.add_argument('--batch',type=int,default=512)
    p.add_argument('--epochs',type=int,default=20)
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--every',type=int,default=4)
    p.add_argument('--lr',type=float,default=.003)
    p.add_argument('--init',type=Path)
    main(p.parse_args())
