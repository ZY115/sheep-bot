"""Rare-event policy training by checkpoint resampling within a deal.

Only synthetic surface decks. At a checkpoint a stopped lane may be
replaced by a surviving replica with the very same hidden deal. No oracle
labels and no hand-picked prefix. All replacement and outcome calculations
are training-only. Testing always plays a single uninterrupted game.
"""
import argparse
import copy
from pathlib import Path
import hashlib
import json
import math
import sys

import torch
from torch.nn import functional as F
from mirror import read,sha
from paired_returns import graph,lift,optimal
from partnership import Partnership
from ppo import Simulator,Arena,validate
from split_weights import compute,parents
import split_replay

ROOT=Path('out/study')
DEVICE='cuda'
T=288


def env(path,size,limit=None):
    return Simulator(path,size,limit=limit,sky=True,tactical=True,capacity=True,relaxed=True)


def new(*shape,kind=torch.int32):
    return torch.empty(*shape,dtype=kind,device=DEVICE)


class Trial:
    def __init__(self,a,net,sim):
        self.a=a
        self.net=net
        self.fixed=copy.deepcopy(net).eval().requires_grad_(False) if a.anchor else None
        self.sim=sim
        self.env=e=Arena(sim,net)
        self.batch=b=a.batch
        self.span=h=a.span
        self.count=s=T//h
        self.k=a.group
        self.g=g=b//self.k
        self.indices=torch.arange(b,device=DEVICE)
        self.base=self.indices[::a.group,None]
        self.ids=new(b).zero_()
        self.before=new(T,b,384)
        self.prev=new(T,b)
        self.picks=new(T,b,kind=torch.long)
        self.actions=new(T,b)
        self.logp=new(T,b,kind=torch.float32)
        self.counts=new(T,b)
        self.events=new(h+1,b,kind=torch.float32)
        self.errors=new((),kind=torch.float32).zero_()
        self.available=new(T,b,kind=torch.bool)
        self.active=new(s,g,a.group,kind=torch.bool)
        self.passed=torch.empty_like(self.active)
        self.parent=new(s,g,a.group,kind=torch.long)
        self.copy=new(b,384)

        def play():
            sim.step(e.prev,self.ids,e.obs,e.mask,e.status)
            valid=e.mask.bool()
            sim.restore(e.obs,valid)
            scores,_=optimal(net,e.obs,valid,a.temperature)
            # Independent Gumbel draws for each policy and each new clone.
            chosen=(scores-torch.empty_like(scores).exponential_().log()).argmax(1)
            e.prev.copy_(chosen)
            actual=sim.states[:,320:].gather(1,chosen[:,None]).squeeze(1)
            logp=scores.log_softmax(1).gather(1,chosen[:,None]).squeeze(1)
            self.errors.add_(e.status[:,3].sum()+(e.status[:,2]>64).sum())
            return chosen,actual,logp,valid.sum(1),e.status[:,0]

        sim.states[:,0]=-1
        self.graph,self.result=graph(play)
        rerun=env(a.decks,a.chunk,1)
        rerun.pool=sim.pool
        rerun.restore=sim.restore
        self.replay=Arena(rerun,net)

    @torch.no_grad()
    def collect(self,audit=False):
        cfg,b,h,s,k,g=self.a,self.batch,self.span,self.count,self.k,self.g
        sim,e=self.sim,self.env
        cases=torch.randint(len(sim.pool),(g,),device=DEVICE,dtype=torch.int32)
        sizes=sim.pool[cases.long(),0]
        self.ids.copy_(cases.repeat_interleave(k))
        # A common discrete range implements exact uniform offsets for every
        # possible nonempty number of survivors in a group.
        shifts=torch.randint(math.lcm(*range(1,k+1)),(s,g),device=DEVICE)
        self.active.zero_()
        self.active[0].fill_(True)
        self.errors.zero_()
        e.prev.zero_()
        sim.states[:,0]=-1
        for q in range(s):
            start=q*h
            for t in range(start,start+h):
                self.before[t].copy_(sim.states)
                self.prev[t].copy_(e.prev)
                self.graph.replay()
                for buf,v in zip((self.picks[t],self.actions[t],self.logp[t],self.counts[t],
                                  self.events[t-start]),self.result):
                    buf.copy_(v)
            # step() applies the previous action. Classify the last transition
            # in a separate call, then copy its pre-transition state, including
            # the pending move. The first call of the next stage replays it.
            self.copy.copy_(sim.states)
            sim.step(e.prev,self.ids,e.obs,e.mask,e.status)
            self.errors.add_(e.status[:,3].sum()+(e.status[:,2]>64).sum())
            self.events[h].copy_(e.status[:,0])
            active=self.active[q]
            valid=self.available[start:start+h]
            valid.copy_((self.events[:h]==0).int().cumprod(0).bool()&active.view(1,b))
            self.errors.add_((valid[0]!=active.flatten()).sum())
            dead=((self.events[1:]<0)&valid).any(0).view(g,k)
            won=((self.events[1:]>0)&valid).any(0).view(g,k)
            passed=self.passed[q]
            passed.copy_(active&~dead)
            final=(sizes[:,None]<=start+h)
            self.errors.add_((won!=(final&passed)).sum())
            self.errors.add_(((~final&passed).flatten()&
                              ((sim.states[:,0]!=self.ids)|(sim.states[:,1]!=sizes.repeat_interleave(k)-start-h))).sum())
            if cfg.plain:
                link=self.indices.view(g,k)%k
            else:
                link=torch.where(final,self.indices.view(g,k)%k,parents(passed,shifts[q]))
            self.parent[q].copy_(link)
            if q+1==s:break
            self.active[q+1].copy_(passed.gather(1,link)&~final)
            gather=(self.base+link).flatten()
            sim.states.copy_(self.copy.index_select(0,gather))
            e.prev.copy_(e.prev.index_select(0,gather))
        value,adv,wins,total=compute(self.active,self.passed,self.parent,sizes,h,
                                     cfg.progress,not cfg.plain)
        update=adv.flatten(1).repeat_interleave(h,dim=0)
        valid=self.available&(self.counts>1)&(update.abs()>1.e-8)
        marked=torch.nonzero(valid.flatten()).flatten()
        if bool(self.errors):raise ValueError(f'Invalid trajectory {self.errors.item()}')
        if audit:
            evidence=split_replay.check(sim.pool[cases.long()].cpu().numpy(),self.actions.cpu().numpy(),
                         self.available.cpu().numpy(),self.counts.cpu().numpy(),self.active.cpu().numpy(),
                         self.passed.cpu().numpy(),self.parent.cpu().numpy(),adv.cpu().numpy(),
                         value.cpu().numpy(),h,cfg.progress,not cfg.plain)
            print('CPU check',evidence,flush=True)
            self.check=evidence
        stats=torch.stack((wins.mean(),total.mean(),(wins>0).float().mean(),
                           self.available.float().sum()/b,valid.float().sum()/b,
                           ((self.parent!=self.indices.view(g,k)%k)&self.active).float().sum()/g,
                           (self.passed&((torch.arange(s,device=DEVICE)[:,None,None]+1)*h>=sizes[:,None])).float().sum()/b))
        return marked,update.flatten(),stats

    @torch.no_grad()
    def restore(self,ids):
        step=ids%self.batch
        r=self.replay
        r.sim.states.copy_(self.before.view(-1,384)[ids])
        r.sim.step(self.prev.flatten()[ids],self.ids[step],r.obs,r.mask,r.status)
        mask=r.mask.bool()
        r.sim.restore(r.obs,mask)
        chosen=self.picks.flatten()[ids]
        actual=r.sim.states[:,320:].gather(1,chosen[:,None]).squeeze(1)
        self.errors.add_((actual!=self.actions.flatten()[ids]).sum()+r.status[:,3].sum()+
                         (r.status[:,0]!=0).sum()+(~mask.gather(1,chosen[:,None])).sum()+
                         (mask.sum(1)!=self.counts.flatten()[ids]).sum())
        return r.obs,mask,chosen

    def train(self,opt,audit=False):
        marked,weight,diagnostic=self.collect(audit)
        a=self.a
        stats=torch.zeros(5,device=DEVICE)
        peak=torch.zeros((),device=DEVICE)
        if not len(marked):
            if audit:raise ValueError('No informative choices for checks')
            return torch.cat((diagnostic,stats))
        norm=weight[marked].square().mean().sqrt().clamp_min(.06)
        for epoch in range(a.epochs):
            order=marked[torch.randperm(len(marked),device=DEVICE)]
            for ix in order.split(a.chunk):
                m=len(ix)
                if m<a.chunk:
                    ix=torch.cat((ix,ix[:1].expand(a.chunk-m)))
                obs,mask,choice=self.restore(ix)
                scores,_=optimal(self.net,obs,mask,a.temperature)
                logs=scores.log_softmax(1)
                lp=logs.gather(1,choice[:,None]).squeeze(1)
                old=self.logp.flatten()[ix]
                if audit:peak=torch.maximum(peak,(lp.detach()-old).abs().max())
                ratio=(lp-old).clamp(-5.,5.).exp()
                adv=(weight[ix]/norm).clamp(-6.,6.)
                objective=-torch.minimum(adv*ratio,adv*ratio.clamp(.87,1.13))
                prob=logs.exp()
                if self.fixed is not None:
                    with torch.no_grad():
                        reference,_=optimal(self.fixed,obs,mask,a.temperature)
                        base=reference.log_softmax(1)
                    kl=(prob*(logs-base)).sum(1)
                else:kl=torch.zeros_like(lp)
                entropy=-(prob*logs).sum(1)
                loss=(objective+a.anchor*kl-a.entropy*entropy)[:m].sum()/a.chunk
                if not audit:
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.net.parameters(),.7)
                    opt.step()
                with torch.no_grad():
                    stats+=torch.stack([c[:m].sum() for c in
                        (objective,kl,entropy,(ratio-1).abs(),(ratio-1).abs()>.13)])
        if bool(self.errors) or not torch.isfinite(stats).all():raise ValueError('Invalid replay')
        if audit:
            self.check.update(chosen=len(marked),epochs=a.epochs,reprojection_error=int(self.errors),
                              max_log_error=peak.item())
            print('reprojected',self.check,flush=True)
            if peak.item()>.10:raise ValueError('Selected action scores changed')
        return torch.cat((diagnostic,stats/(len(marked)*a.epochs)))


def main(a):
    if not __debug__ or sys.platform!='win32' or not torch.cuda.is_available():
        raise RuntimeError('Windows CUDA with assertions required')
    if not (2<=a.group<=16 and a.batch%a.group==0 and 1<=a.batch<=2048 and 0<a.span<=144
            and T%a.span==0 and 1<=a.chunk<=4096 and 0<=a.progress<=5 and a.iterations>=0
            and a.epochs>=1 and .1<=a.temperature<=2 and a.lr>0 and a.log>0 and a.save>0
            and 0<a.check and a.check%a.batch==0 and a.anchor>=0):
        raise ValueError('Inconsistent training schedule')
    if a.decks.resolve()==a.test.resolve() or a.out.exists():raise ValueError('Check data and output paths')
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32=False
    sim=env(a.decks,a.batch)
    lift(sim,a.height)
    test=sim.load(a.test,a.check)
    if len(test)!=a.check or int(test[:,0].max())>285:raise ValueError('Check validation size')
    net=Partnership(read(a.primary,True),read(a.partner,False),a.tune,0.).to(DEVICE)
    net.train()
    opt=torch.optim.AdamW([p for p in net.parameters()if p.requires_grad],
                          lr=a.lr,eps=1e-5,weight_decay=.001,fused=True)
    trainer=Trial(a,net,sim)
    inputs=[a.decks,a.test,a.primary,a.partner,a.height]
    files=['split_training.py','split_replay.py','split_weights.py','check_split.py','mirror.py',
           'ppo.py','cuda.py','height.py','paired_returns.py','partnership.py','export.py']
    meta=dict(args=vars(a),device=torch.cuda.get_device_name(0),torch=torch.__version__,
              kernel=hashlib.sha256(sim.source).hexdigest(),
              data={str(v):sha(v)for v in inputs},size=len(sim.pool),
              code={s:sha(Path(__file__).with_name(s))for s in files})
    a.out.mkdir()
    (a.out/'args.json').write_text(json.dumps(meta,default=str,indent=2)+'\n')
    checks=[]
    def save(it):
        result=validate(sim,net,test,a.check)
        net.save(a.out,it)
        result['iteration']=it
        print('one path per test deal',result,flush=True)
        checks.append(result)
        (a.out/'report.json').write_text(json.dumps(checks,indent=2)+'\n')
    trainer.train(opt,audit=True)
    (a.out/'audit.json').write_text(json.dumps(trainer.check,indent=2)+'\n')
    save(0)
    total=0
    count=0
    for it in range(1,a.iterations+1):
        opt.param_groups[0]['lr']=a.lr*min(it/16.,1.)*(.2+.8*math.cos(.5*math.pi*it/a.iterations))
        total=total+trainer.train(opt)
        count+=1
        if it%a.log==0 or it==a.iterations:
            names=['win_est','objective','any_win','actions','informative','replacements','raw_particles',
                   'loss','kl','entropy','ratio_error','clipped']
            stats=dict(iteration=it,**dict(zip(names,(total/count).tolist())))
            print('iteration',it,'estimate',round(stats['win_est'],5),'actions',round(stats['actions'],2),
                  'choices',round(stats['informative'],2),'kl',round(stats['kl'],6),flush=True)
            with (a.out/'iterations.jsonl').open('a')as f:f.write(json.dumps(stats)+'\n')
            total=count=0
        if it%a.save==0 or it==a.iterations:save(it)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    for key,value in dict(decks='isotropic-train.bin',test='uniform-test.bin',
                          primary='duet2/player-4000.pt',partner='duet2/partner-4000.pt',
                          height='hs1/height-24.pt').items():
        p.add_argument('--'+key,type=Path,default=ROOT/value)
    for key,value in dict(group=8,span=36,epochs=1,iterations=600,log=20,save=100,
                          check=4096,seed=748651097,batch=256,chunk=2048).items():
        p.add_argument('--'+key,type=int,default=value)
    for key,value in dict(progress=.25,anchor=.02,entropy=.001,lr=.000055,temperature=.85).items():
        p.add_argument('--'+key,type=float,default=value)
    p.add_argument('--plain',action='store_true')
    p.add_argument('--tune',choices=('both','partner','primary'),default='both')
    main(p.parse_args())
