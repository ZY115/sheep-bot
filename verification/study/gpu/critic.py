"""Learn the outcome of a complete masked-policy continuation.

One sample is a public-state inventory before an action. The remaining deck
and the outcome are training labels. At test time the estimator is called
only inside a hypothesized layout, after simulated reveals. Whole validation
games use their own generator seed range.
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
from ppo import Simulator, Player, Arena

FEAT=192
HEADS=4

class Segment:
    def __init__(self,sim,player):
        self.sim=sim
        self.actor=Arena(sim,player)
        self.ids=torch.zeros_like(self.actor.prev)
        self.noise=torch.zeros((sim.batch,1),device='cuda')
        self.indices=torch.arange(sim.batch,device='cuda')
        self.steps=torch.arange(286,device='cuda')[:,None]
        self.history=torch.empty((286,sim.batch,FEAT),device='cuda',dtype=torch.float16)
        self.events=torch.empty((286,sim.batch,4),device='cuda')
        self.graph=torch.cuda.CUDAGraph()
        side=torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(4):self.step()
        torch.cuda.current_stream().wait_stream(side)
        with torch.cuda.graph(self.graph):self.step()

    @torch.no_grad()
    def step(self):
        a=self.actor
        self.sim.step(a.prev,self.ids,a.obs,a.mask,a.status)
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            z,_=a.net(a.obs,a.mask.bool())
        z=z-torch.empty_like(z).exponential_().log()*self.noise
        a.prev.copy_(z.argmax(1))

    @torch.no_grad()
    def generate(self,ids,training=True):
        self.sim.states[:,0]=-1
        self.ids.copy_(ids)
        if training:self.noise.uniform_(0.,2.5)
        else:self.noise.zero_()
        self.graph.replay()
        for k in range(286):
            self.history[k].copy_(self.sim.summary)
            self.graph.replay()
            self.events[k].copy_(self.actor.status)
        won,left,n,err=self.events.unbind(-1)
        stop=torch.where(won!=0,self.steps,286).amin(0)
        if (err.sum()+(n>64).sum()+(stop>285).sum()).item():
            raise RuntimeError('Invalid CUDA trajectory')
        win=won[stop,self.indices]>0
        remaining=left[stop,self.indices]
        a,b=torch.where(self.steps<=stop)
        obs=self.history[a,b]
        length=(stop[b]-a+1).float()
        if not torch.equal(obs[:,0].float()-remaining[b],length):
            raise RuntimeError('Off by one in outcome alignment')
        w=win[b].float()
        # Only the first output predicts an actual win. Auxiliary heads help
        # distinguish good moves on difficult boards with rare wins.
        y=torch.stack((w,length/obs[:,0].float(),
                       torch.maximum(w,1-(-length/9).exp()),
                       torch.maximum(w,1-(-length/56).exp())),1)
        return obs,y,win.sum()

class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('scale',torch.full((FEAT,),.5))
        self.scale[:14]=torch.tensor([.005,.05,.06,.25,1.,.5,.5,.5,.5,.5,.2,.0625,.05,.005])
        self.first=nn.Linear(FEAT,64)
        self.mid=nn.Linear(64,32)
        self.last=nn.Linear(32,HEADS)
    def forward(self,x):
        z=F.relu(self.first(x.float()*self.scale))
        return self.last(F.relu(self.mid(z)))
    @torch.no_grad()
    def export(self,path):
        arrays=[self.first.weight.T*self.scale[:,None],self.first.bias,
                self.mid.weight.T,self.mid.bias,self.last.weight.T,self.last.bias]
        data=b'CV01'+b''.join(a.cpu().numpy().astype('<f4').tobytes() for a in arrays)
        path.write_bytes(data)
        return hashlib.sha256(data).hexdigest()

@torch.no_grad()
def evaluate(net,valid):
    yvec=[]
    for x,y in valid:
        out=torch.cat([net(a) for a in x.split(8192)])
        yvec.append(torch.cat((F.binary_cross_entropy_with_logits(out,y,reduction='none'),
                                (out.sigmoid()-y).square()),1))
    return [round(v,6) for v in torch.cat(yvec).mean(0).tolist()]

def main(args):
    t0=time.monotonic()
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=True
    assert args.check%args.batch==0 and args.check>0
    args.out.mkdir(parents=True,exist_ok=False)
    config=dict(args=vars(args),player=hashlib.sha256(args.player.read_bytes()).hexdigest(),
                torch=torch.__version__,gpu=torch.cuda.get_device_name())
    print(config,flush=True)
    weights=torch.load(args.player,map_location='cuda',weights_only=True)
    plus=weights['first.weight'].size(1)==128
    sim=Simulator(args.decks,args.batch,aggregate=True,limit=args.limit,relaxed=args.relaxed,plus=plus)
    check=Simulator(args.test,args.batch,aggregate=True,relaxed=args.relaxed,plus=plus)
    assert args.check<=len(check.pool)
    actor=Player('fuse.weight' in weights,plus).cuda().eval()
    actor.load_state_dict(weights)
    val=Segment(check,actor)
    valid=[]
    wins=0
    for offset in range(0,args.check,args.batch):
        obs,y,w=val.generate(val.indices+offset,False)
        valid.append((obs,y))
        wins+=int(w.item())
    print('check games',args.check,'wins',wins,flush=True)
    train=Segment(sim,actor)
    net=Predictor().cuda()
    if args.init:net.load_state_dict(torch.load(args.init,map_location='cuda',weights_only=True))
    opt=torch.optim.AdamW(net.parameters(),lr=args.lr,fused=True,weight_decay=.005)
    weights=torch.tensor([1.,.4,.85,.4],device='cuda')
    history=[]
    total=0
    for it in range(args.iterations+1):
        if it:
            ids=torch.randint(len(sim.pool),(sim.batch,),device='cuda',dtype=torch.int32)
            obs,y,_=train.generate(ids)
            total+=len(y)
            opt.param_groups[0]['lr']=args.lr*min(1.,it/6)*(.08+.92*math.cos(.5*math.pi*it/args.iterations))
            for _ in range(args.epochs):
                for idx in torch.randperm(len(y),device='cuda').split(args.chunk):
                    out=net(obs[idx])
                    loss=F.binary_cross_entropy_with_logits(out,y[idx],weight=weights)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(),1.)
                    opt.step()
        if it%args.save==0 or it==args.iterations:
            metrics=evaluate(net,valid)
            digest=net.export(args.out/f'value-{it}.bin')
            torch.save(net.state_dict(),args.out/f'value-{it}.pt')
            report=dict(iteration=it,states=total,metrics=metrics,sha256=digest,
                        elapsed=round(time.monotonic()-t0,2))
            assert all(math.isfinite(v) for v in metrics)
            history.append(report)
            print(report,flush=True)
            (args.out/'report.json').write_text(json.dumps(dict(**config,history=history,wins=wins),default=str,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('player',type=Path)
    p.add_argument('--decks',type=Path,default=Path('out/study/rich.bin'))
    p.add_argument('--test',type=Path,default=Path('out/study/control.bin'))
    p.add_argument('--init',type=Path)
    p.add_argument('--relaxed',action='store_true')
    p.add_argument('--batch',type=int,default=1024)
    p.add_argument('--limit',type=int)
    p.add_argument('--check',type=int,default=4096)
    p.add_argument('--iterations',type=int,default=512)
    p.add_argument('--save',type=int,default=64)
    p.add_argument('--epochs',type=int,default=1)
    p.add_argument('--chunk',type=int,default=4096)
    p.add_argument('--lr',type=float,default=.003)
    p.add_argument('--seed',type=int,default=2471233)
    main(p.parse_args())
