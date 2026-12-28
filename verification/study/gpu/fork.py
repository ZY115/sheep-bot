"""Train by intervening on one action in a synthetic trajectory.

For each mask, duplicate the entire simulator state *before* clicking.
Sample two distinct, plausible root actions. After that use the same frozen
masked actor on both paths. They share the whole hidden deal, so differences
have much lower noise when two paths soon meet again. The optimized model
only sees the original masked action tensor. No deal/branch ID is a feature.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time
import torch
import torch.nn.functional as F
from distill import read
from ppo import Arena,Simulator,validate
from critic import Predictor

class Fork:
    def __init__(self,sim,actor,estimator,args):
        self.main=Arena(sim,actor)
        # Share the same training pool. State arrays must never be aliased.
        shadow=Simulator(args.decks,2*sim.batch,aggregate=True,limit=1)
        shadow.pool=sim.pool
        self.dual=Arena(shadow,actor)
        self.critic=estimator
        self.args=args
        b=sim.batch
        self.edges=torch.empty((b,2),device='cuda',dtype=torch.int32)
        self.done=torch.zeros(b*2,device='cuda',dtype=torch.bool)
        self.reward=torch.zeros(b*2,device='cuda')
        self.total=torch.zeros((),device='cuda')
        self.left=torch.ones(b*2,device='cuda')
        self.ids=torch.arange(b*2,device='cuda',dtype=torch.int32)%len(sim.pool)
        self.ix=torch.arange(b,device='cuda',dtype=torch.long)
        self.report=torch.zeros(6,device='cuda')
        # Capture only a single continuation step. The number of steps can
        # be varied without compiling a graph for every rollout horizon.
        self.stem,self.reference=self.capture(self.start)
        sim.states[:,0]=-1
        self.stem.replay()
        self.branch=self.capture(self.copy)[0]
        self.branch.replay()
        self.follow,self.result=self.capture(self.play)
        sim.states[:,0]=-1
        self.total.zero_()
        self.report.zero_()
        for _ in range(32):self.stem.replay()

    @torch.no_grad()
    def capture(self,fn):
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(4):fn()
        torch.cuda.current_stream().wait_stream(stream)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            data=fn()
        return graph,data

    @torch.no_grad()
    def start(self):
        a=self.main
        reset=torch.randint(len(a.sim.pool),a.prev.shape,dtype=torch.int32,device='cuda')
        a.sim.step(a.prev,reset,a.obs,a.mask,a.status)
        self.total+=a.status[:,3].sum()+(a.status[:,2]>64).sum()
        legal=a.mask.bool()
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            z,_=a.net(a.obs,legal)
        drive=z-self.args.noise*torch.empty_like(z).exponential_().log()
        a.prev.copy_(drive.argmax(1))
        # Choose from two temperatures. Include the behavioral action in
        # most pairs, but also compare alternatives without it.
        temp=self.args.temp*(.5+torch.rand_like(a.mask[:,:1]))
        score=z/temp-torch.empty_like(z).exponential_().log()
        score[self.ix,a.prev.long()]+=torch.where(torch.rand_like(a.mask[:,0])<.75,1.e7,0.)
        two=score.topk(2,1).indices
        self.edges.copy_(torch.where(legal.sum(1,keepdims=True)>1,two,two[:,:1]))
        return z

    @torch.no_grad()
    def copy(self):
        a,d=self.main,self.dual
        d.sim.states.view(2,a.sim.batch,-1).copy_(a.sim.states)
        d.prev.copy_(self.edges.T.reshape(-1))
        self.left.copy_(d.sim.states[:,1])
        self.done.zero_()
        self.reward.zero_()
        self.total+=((a.mask.gather(1,self.edges.long())<.5).sum()+
                     ((self.edges[:,0]==self.edges[:,1])&(a.mask.sum(1)>1)).sum())

    @torch.no_grad()
    def play(self):
        d=self.dual
        d.sim.step(d.prev,self.ids,d.obs,d.mask,d.status)
        self.total+=d.status[:,3].sum()+(d.status[:,2]>64).sum()
        end=d.status[:,0]!=0
        progress=1.-d.status[:,1]/self.left
        terminal=(d.status[:,0]>0).float()
        r=self.args.win*terminal+(1.-self.args.win)*progress
        self.reward.copy_(torch.where(end&~self.done,r,self.reward))
        self.done.logical_or_(end)
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            choice,_=d.net(d.obs,d.mask.bool())
        d.prev.copy_(choice.argmax(1))
        return choice

    @torch.no_grad()
    def batch(self,horizon):
        for _ in range(self.args.stride):self.stem.replay()
        self.branch.replay()
        for _ in range(horizon):self.follow.replay()
        d=self.dual
        y=self.critic(d.sim.summary).sigmoid()
        remain=d.sim.states[:,1]/self.left
        progress=1.-(1.-y[:,1])*remain
        value=self.args.win*y[:,0]+(1.-self.args.win)*progress
        score=torch.where(self.done,self.reward,value).view(2,-1)
        adv=score[0]-score[1]
        active=self.edges[:,0]!=self.edges[:,1]
        # Identify transpositions from the bit-exact inventory, not a hash.
        gone=d.sim.states[:,32:320].view(2,len(adv),-1)
        merge=(gone[0]==gone[1]).all(1)&~self.done.view(2,-1).any(0)
        stop=self.done.view(2,-1).all(0)
        adv.masked_fill_(merge|~active,0.)
        self.report+=torch.stack((active.sum(),(active&merge).sum(),(active&stop).sum(),
                                 (adv.abs()>.01).sum(),adv.abs().sum(),adv.sum()))
        return self.main.obs,self.main.mask.bool(),self.reference,self.edges.long(),adv

def fit(a):
    t0=time.monotonic()
    torch.manual_seed(a.seed)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=True
    teacher=read(a.teacher).eval()
    for p in teacher.parameters():p.requires_grad_(False)
    student=read(a.teacher,True)
    critic=Predictor().cuda().eval()
    critic.load_state_dict(torch.load(a.critic,weights_only=True,map_location='cuda'))
    for p in critic.parameters():p.requires_grad_(False)
    sim=Simulator(a.decks,a.batch,limit=a.limit)
    test=sim.load(a.test)
    assert a.check<=len(test) and a.horizon>=2 and 0<a.stride<=32
    cfg=dict(args=vars(a),teacher=hashlib.sha256(a.teacher.read_bytes()).hexdigest(),
             value=hashlib.sha256(a.critic.read_bytes()).hexdigest(),
             gpu=torch.cuda.get_device_name(),version=torch.__version__,history=[])
    print(cfg,flush=True)
    task=Fork(sim,teacher,critic,a)
    a.out.mkdir(parents=True,exist_ok=False)
    opt=torch.optim.AdamW(student.parameters(),lr=a.lr,weight_decay=.001,eps=1.e-5,fused=True)
    metrics=torch.zeros(4,device='cuda')
    last=time.monotonic()
    for it in range(a.iterations+1):
        if it:
            opt.param_groups[0]['lr']=a.lr*min(1.,it/100.)*(.10+.90*math.cos(.5*math.pi*it/a.iterations))
            x,mask,ref,pair,adv=task.batch(a.horizon)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                z,v=student(x,mask)
            ref_gap=ref.gather(1,pair)
            new_gap=z.gather(1,pair)
            gap=(new_gap[:,0]-new_gap[:,1])-a.anchor*(ref_gap[:,0]-ref_gap[:,1])
            # A relative preference with a behavior anchor. Equal outcomes
            # have no preference gradient. KL prevents forgetting the rest.
            w=adv.abs().clamp(max=.45)
            preference=(F.softplus(-adv.sign()*gap/a.scale)*w).sum()/w.sum().clamp(min=1.)
            policy=F.log_softmax(z/a.temp,1)
            target=F.softmax(ref/a.temp,1)
            kl=F.kl_div(policy,target,reduction='batchmean')
            loss=preference+a.keep*kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(),1.)
            opt.step()
            with torch.no_grad():
                metrics+=torch.stack((preference,kl,(z.argmax(1)==ref.argmax(1)).float().mean(),
                                     ((gap*adv>0)*w).sum()/w.sum().clamp(min=1.)))
        if it and it%a.log==0:
            avg=(metrics/a.log).tolist()
            stat=task.report.tolist()
            elapsed=time.monotonic()-last
            assert task.total.item()==0 and all(math.isfinite(x) for x in avg+stat)
            diagnostic=[stat[0]/(a.batch*a.log),*[x/max(1,stat[0]) for x in stat[1:]]]
            print('pair',it,'pref, KL, match, sign',[round(x,4) for x in avg],
                  'eligible, merged, terminal, changed, abs, mean',[round(x,4) for x in diagnostic],
                  'pairs/s',int(a.batch*a.log/elapsed),'VRAM',torch.cuda.max_memory_allocated()//2**20,flush=True)
            metrics.zero_()
            task.report.zero_()
            last=time.monotonic()
        if it%a.save==0 or it==a.iterations:
            assert task.total.item()==0
            stats=validate(sim,student,test,a.check)
            stats.update(iteration=it,seconds=round(time.monotonic()-t0,3),pairs=it*a.batch)
            cfg['history'].append(stats)
            torch.save(student.state_dict(),a.out/f'player-{it}.pt')
            (a.out/'report.json').write_text(json.dumps(cfg,indent=2,default=str)+'\n')
            print('validation',stats,flush=True)
            last=time.monotonic()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--teacher',type=Path,default=Path('out/study/ppo2/player-12000.pt'))
    p.add_argument('--critic',type=Path,default=Path('out/study/compact1/value-448.pt'))
    p.add_argument('--decks',type=Path,default=Path('out/study/rich.bin'))
    p.add_argument('--test',type=Path,default=Path('out/study/control.bin'))
    p.add_argument('--batch',type=int,default=2048)
    p.add_argument('--limit',type=int,default=131072)
    p.add_argument('--check',type=int,default=4096)
    p.add_argument('--iterations',type=int,default=4800)
    p.add_argument('--save',type=int,default=400)
    p.add_argument('--log',type=int,default=100)
    p.add_argument('--stride',type=int,default=4)
    p.add_argument('--horizon',type=int,default=32)
    p.add_argument('--temp',type=float,default=3.)
    p.add_argument('--noise',type=float,default=.85)
    p.add_argument('--win',type=float,default=.7)
    p.add_argument('--scale',type=float,default=2.)
    p.add_argument('--anchor',type=float,default=.9)
    p.add_argument('--keep',type=float,default=.2)
    p.add_argument('--lr',type=float,default=.00027)
    p.add_argument('--seed',type=int,default=218301)
    fit(p.parse_args())
