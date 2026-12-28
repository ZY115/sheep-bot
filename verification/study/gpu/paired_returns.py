"""Continuation policy training on matched, partially observed positions.

A frozen policy supplies prefixes of synthetic games. Each prefix spawns
independent sampled continuations with exactly the same remaining hidden
deal. Only their win/loss contrast enters the policy gradient. The complete
state stays in the simulator, never in the deployed observation or model.
"""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import torch
import torch.nn.functional as F
from ppo import Arena,Player,Simulator,validate
from height import Estimator,FIELDS

T=286
DEVICE='cuda'


def sha(path):
    with path.open('rb') as src:return hashlib.file_digest(src,'sha256').hexdigest()


def lift(sim,model_file):
    model=Estimator().cuda().eval().requires_grad_(False)
    model.load_state_dict(torch.load(model_file,weights_only=True,map_location=DEVICE))
    depth=[j for j in FIELDS if j in (12,40,41,42,43,44,74,83,87,96,97,98)]
    fields=torch.tensor(depth,device=DEVICE)
    keep=torch.tensor([FIELDS.index(j) for j in depth],device=DEVICE)

    def restore(x,mask):
        h=model(x[:,:,:192],mask,True).index_select(2,keep)
        base=x.index_select(2,fields)
        x.index_copy_(2,fields,(base+(h-base))*mask[:,:,None])
    sim.restore=restore


def actor(file):
    net=Player(side=True).cuda()
    net.load_state_dict(torch.load(file,map_location=DEVICE,weights_only=True))
    return net


@torch.no_grad()
def graph(step):
    side=torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):step()
    torch.cuda.current_stream().wait_stream(side)
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        output=step()
    return g,output


def optimal(model,obs,mask,temperature):
    with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
        logits,value=model(obs,mask)
    return (logits/temperature).masked_fill(~mask,-1.e8),value


class Table:
    """Generate teacher trajectories once. A route is stored as physical
    simulator actions so repeated geometric positions remain distinct.
    """
    @torch.no_grad()
    def __init__(self,sim,model):
        count=len(sim.pool)
        b=sim.batch
        self.steps=torch.empty(count,dtype=torch.int32,device=DEVICE)
        self.taps=torch.empty((count,T),dtype=torch.int16,device=DEVICE)
        reset=torch.arange(b,device=DEVICE,dtype=torch.int32)%count
        ids=torch.arange(b,device=DEVICE,dtype=torch.int32)
        env=Arena(sim,model)
        errors=torch.zeros((),device=DEVICE)
        def play():
            sim.step(env.prev,reset,env.obs,env.mask,env.status)
            mask=env.mask.bool()
            sim.restore(env.obs,mask)
            logits,_=optimal(model,env.obs,mask,1.)
            item=logits.argmax(1)
            env.prev.copy_(item)
            key=sim.states[:,320:].gather(1,item[:,None]).squeeze(1)
            errors.add_(env.status[:,3].sum()+(env.status[:,2]>64).sum())
            return key,env.status[:,0]!=0,env.status[:,1].int()
        call,(key,ended,left)=graph(play)
        natural=sim.pool[:,0]
        current=torch.empty((b,T),device=DEVICE,dtype=torch.int16)
        for start in range(0,count,b):
            sim.states[:,0]=-1
            reset.copy_((ids+start)%count)
            steps=torch.full_like(reset,-1)
            for k in range(T):
                call.replay()
                current[:,k].copy_(key)
                steps=torch.where(ended&(steps<0),k,steps)
            m=min(count-start,b)
            self.steps[start:start+m]=steps[:m]
            self.taps[start:start+m]=current[:m]
        if errors.item() or (self.steps<=0).any() or (self.steps>natural).any():
            raise RuntimeError('invalid base trajectory')
        self.won=self.steps==natural
        print('frozen teacher',int(self.won.sum()),'wins on',count,'practice games',flush=True)

    @torch.no_grad()
    def prefixes(self,sim,cases,span,initial):
        # All but the last taken card have already been removed. The next
        # kernel call processes that last click before returning a public View.
        n=len(cases)
        lengths=self.steps[cases]
        ago=torch.randint(1,span+1,(n,),device=DEVICE,dtype=torch.int32)
        start=(lengths-ago).clamp_min(0)
        start=torch.where(torch.rand(n,device=DEVICE)<initial,0,start)
        state=torch.zeros((n,384),device=DEVICE,dtype=torch.int32)
        state[:,0]=torch.where(start>0,cases,-1)
        state[:,1]=sim.pool[cases,0]-(start-1).clamp_min(0)
        indices=self.taps[cases].long()
        recorded=torch.arange(T,device=DEVICE)[None,:]<(start-1)[:,None]
        active=torch.where(recorded,indices,0)
        # The same card cannot have been taken twice. A subset of an
        # observed history is never spliced onto a different board.
        state[:,32:320].scatter_add_(1,active,recorded.int())
        label=sim.pool[cases[:,None],2+19*active]
        state[:,8:28].scatter_add_(1,label.long(),recorded.int())
        state[:,320]=indices.gather(1,(start.long()-1).clamp_min(0)[:,None]).squeeze(1).int()
        return state,start


class Game:
    def __init__(self,sim,frozen,learner,a):
        self.sim=sim
        self.trace=Table(sim,frozen)
        self.teacher=frozen
        self.learner=learner
        self.k=a.group
        self.a=a
        self.batch=b=sim.batch
        self.env=env=Arena(sim,learner)
        self.reset=torch.zeros(b,device=DEVICE,dtype=torch.int32)
        # Save compact pre-action states. Each update reconstructs the
        # exact public observation; a shape check prevents index corruption.
        self.before=torch.empty((T,b,384),device=DEVICE,dtype=torch.int32)
        self.prev=torch.empty((T,b),device=DEVICE,dtype=torch.int32)
        self.choice=torch.empty((T,b),device=DEVICE,dtype=torch.long)
        self.physical=torch.empty((T,b),device=DEVICE,dtype=torch.int32)
        self.logp=torch.empty((T,b),device=DEVICE)
        self.value=torch.empty((T,b),device=DEVICE)
        self.count=torch.empty((T,b),device=DEVICE,dtype=torch.int32)
        self.errors=torch.zeros((),device=DEVICE)
        self.episode=torch.empty(b,device=DEVICE,dtype=torch.int32)
        self.left=torch.empty_like(self.episode)
        self.episode.fill_(-1)
        self.left.zero_()

        def play():
            sim.step(env.prev,self.reset,env.obs,env.mask,env.status)
            mask=env.mask.bool()
            sim.restore(env.obs,mask)
            z,value=optimal(learner,env.obs,mask,a.temperature)
            chosen=(z-torch.empty_like(z).exponential_().log()).argmax(1)
            env.prev.copy_(chosen)
            actual=sim.states[:,320:].gather(1,chosen[:,None]).squeeze(1)
            lp=z.log_softmax(1).gather(1,chosen[:,None]).squeeze(1)
            self.errors.add_(env.status[:,3].sum()+(env.status[:,2]>64).sum())
            return chosen,actual,lp,value,mask.sum(1),env.status[:,0]!=0,env.status[:,1].int()

        sim.states[:,0]=-1
        self.play,self.results=graph(play)
        chunk=a.chunk
        self.replay=replay=Simulator(a.decks,chunk,limit=1,sky=True,relaxed=True)
        replay.pool=sim.pool
        replay.restore=sim.restore
        self.rebuild=Arena(replay,learner)

    @torch.no_grad()
    def collect(self):
        a=self.a
        b=self.batch
        cases=torch.randint(len(self.sim.pool),(b//self.k,),device=DEVICE,dtype=torch.int32)
        state,starts=self.trace.prefixes(self.sim,cases,a.span,a.initial)
        self.reset.copy_(cases.repeat_interleave(self.k))
        self.sim.states.copy_(state.repeat_interleave(self.k,dim=0))
        self.env.prev.zero_();self.episode.fill_(-1);self.errors.zero_()
        for t in range(T):
            self.before[t].copy_(self.sim.states);self.prev[t].copy_(self.env.prev)
            self.play.replay()
            pick,key,prob,value,count,ended,left=self.results
            self.choice[t].copy_(pick)
            self.physical[t].copy_(key)
            self.logp[t].copy_(prob)
            self.value[t].copy_(value)
            self.count[t].copy_(count)
            first=ended&(self.episode<0)
            self.episode.copy_(torch.where(first,t,self.episode))
            self.left.copy_(torch.where(first,left,self.left))
            if (t+1)%48==0 and bool((self.episode>=0).all()):break
        if (self.episode<1).any() or self.errors.item():raise ValueError('illegal reset or move')
        length=self.sim.pool[self.reset,0]
        if not torch.equal(starts.repeat_interleave(self.k)+self.episode,length-self.left):
            raise ValueError('reset and prefix not aligned')
        win=self.left==0
        reward=torch.where(win,1.,-1.-a.progress*self.left/length)
        payoff=reward.view(-1,self.k)
        other=(payoff.sum(1,keepdim=True)-payoff)/(self.k-1)
        diff=(payoff-other).view(-1)
        clock=torch.arange(T,device=DEVICE)[:,None]
        age=(self.episode[None]-clock-1)
        valid=(age>=0)&(self.count>1)
        # Difference is the leave-one-out estimate on identical hidden
        # worlds. Standard visible critic baseline is optional. Neither
        # sees the sampled action when setting the baseline for its return.
        adv=(1.-a.critic_mix)*diff[None]+a.critic_mix*(reward[None]-self.value)
        adv=adv*(a.gamma**age.clamp_min(0))
        valid&=adv.abs()>1e-7
        before=win.view(-1,self.k).sum(1)
        ambiguous=(before>0)&(before<self.k)
        stats=torch.stack((win.float().mean(),ambiguous.float().mean(),
                          self.left.float().mean(),self.episode.float().mean(),starts.float().mean(),
                          self.trace.won[cases].float().mean(),valid.sum().float()))
        return torch.nonzero(valid.flatten(),as_tuple=False).flatten(),adv.flatten(),reward,stats

    @torch.no_grad()
    def restore(self,flat):
        # Reprojection is part of the environment, separate from learning.
        b=self.batch
        ids=flat%b
        r=self.rebuild
        r.sim.states.copy_(self.before.view(-1,384).index_select(0,flat))
        old=self.prev.flatten().index_select(0,flat)
        r.sim.step(old,self.reset[ids],r.obs,r.mask,r.status)
        mask=r.mask.bool()
        r.sim.restore(r.obs,mask)
        choice=self.choice.flatten().index_select(0,flat)
        action=r.sim.states[:,320:].gather(1,choice[:,None]).squeeze(1)
        self.errors.add_((action!=self.physical.flatten()[flat]).sum()+r.status[:,3].sum()+
                         (r.status[:,0]!=0).sum()+(~mask.gather(1,choice[:,None])).sum()+
                         (mask.sum(1)!=self.count.flatten()[flat]).sum())
        return r.obs,mask,choice

    def update(self,trajectory,opt,verify=False):
        indices,adv,reward,summary=trajectory
        a=self.a
        total=torch.zeros(6,device=DEVICE)
        if not len(indices):return torch.cat((summary,total))
        norm=torch.sqrt(adv[indices].square().mean()+.02).clamp_min(.25)
        peak=torch.zeros((),device=DEVICE)
        for epoch in range(a.epochs):
            shuffled=indices[torch.randperm(len(indices),device=DEVICE)]
            for j in range(0,len(indices),a.chunk):
                ids=shuffled[j:j+a.chunk]
                size=len(ids)
                if size<a.chunk:
                    ids=F.pad(ids,(0,a.chunk-size),value=int(ids[0]))
                x,mask,action=self.restore(ids)
                z,value=optimal(self.learner,x,mask,a.temperature)
                lp=z.log_softmax(1)
                current=lp.gather(1,action[:,None]).squeeze(1)
                old=self.logp.flatten()[ids]
                if verify and not epoch:
                    peak=torch.maximum(peak,(current-old).detach().abs().max())
                ratio=(current-old).clamp(-5,5).exp()
                estimate=(adv[ids]/norm).clamp(-5.,5.)
                policy=-torch.minimum(ratio*estimate,ratio.clamp(.85,1.15)*estimate)
                error=(value-reward[ids%self.batch]).square()
                entropy=-(lp*lp.exp()).sum(1)
                if a.anchor:
                    with torch.no_grad():
                        ref,_=optimal(self.teacher,x,mask,a.temperature)
                        logq=ref.log_softmax(1)
                    kl=((lp-logq)*lp.exp()).sum(1)
                else:kl=entropy*0
                loss=(policy+a.critic*error+a.anchor*kl-a.entropy*entropy)[:size].sum()/a.chunk
                if not verify:
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.learner.parameters(),.7)
                    opt.step()
                with torch.no_grad():
                    total+=torch.stack(tuple(x[:size].sum() for x in
                          (policy,entropy,kl,error,(ratio-1).abs(),(ratio-1).abs()>.15)))
        if self.errors.item() or not torch.isfinite(total).all():raise ValueError('trajectory mismatch')
        if verify:
            print('checked',len(indices),'decisions, maximum log probability difference',float(peak),flush=True)
            if peak.item()>.12:raise ValueError('behavior probabilities changed')
        return torch.cat((summary,total/(len(indices)*a.epochs)))


def main(a):
    if a.batch%a.group or a.group<2 or a.chunk<128 or a.check%a.batch or a.epochs<1:
        raise ValueError('bad batch or group')
    if not 0<=a.critic_mix<=1 or not 0<=a.initial<=1 or not .01<=a.temperature<=3:
        raise ValueError('bad temperature or ratio')
    torch.manual_seed(a.seed)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=True
    a.out.mkdir(exist_ok=False,parents=True)
    sim=Simulator(a.decks,a.batch,limit=a.limit,sky=True,relaxed=True)
    lift(sim,a.height)
    validation=sim.load(a.test)
    assert a.check<=len(validation) and a.decks.resolve()!=a.test.resolve()
    net=actor(a.init)
    teacher=copy.deepcopy(net).eval().requires_grad_(False)
    print('decks',len(sim.pool),'group',a.group,'temperature',a.temperature,flush=True)
    (a.out/'args.json').write_text(json.dumps(dict(options=vars(a),torch=torch.__version__,
                                      device=torch.cuda.get_device_name(),weights=sha(a.init),height=sha(a.height)),
                                      indent=2,default=str)+'\n')
    game=Game(sim,teacher,net,a)
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,eps=1.e-5,weight_decay=.001,fused=True)
    game.update(game.collect(),opt,True)
    history=[]
    def save(it):
        result=validate(sim,net,validation,a.check)
        result.update(iteration=it)
        history.append(result)
        torch.save(net.state_dict(),a.out/f'player-{it}.pt')
        (a.out/'report.json').write_text(json.dumps(history,indent=2)+'\n')
        print('validation',result,flush=True)
    save(0)
    log=torch.zeros(13,device=DEVICE)
    for it in range(1,a.iterations+1):
        train=game.collect()
        opt.param_groups[0]['lr']=a.lr*min(1.,it/20.)*(.15+.85*math.cos(.5*math.pi*it/a.iterations))
        log+=game.update(train,opt)
        if it%a.log==0:
            data=[round(v,5) for v in (log/a.log).tolist()]
            print('learn',it,'win',data[0],'mixed',data[1],'left',data[2],
                  'tail',data[3],'prefix',data[4],'base',data[5],'eligible',round(data[6]),
                  'loss',data[7],'entropy',data[8],'kl',data[9],'value',data[10],
                  'change',data[11],'clip',data[12],flush=True)
            log.zero_()
        if it%a.save==0 or it==a.iterations:save(it)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    for key,path in [('init','vision1/player-16000.pt'),('height','hs1/height-24.pt'),
                     ('decks','surf-train.bin'),('test','surf-test.bin')]:
        p.add_argument('--'+key,type=Path,default=Path('out/study')/path)
    for k,v in dict(batch=512,group=4,chunk=2048,epochs=2,check=4096,limit=65536,
                    iterations=2400,seed=7215081,span=160,save=100,log=10).items():
        p.add_argument('--'+k,type=int,default=v)
    for k,v in dict(lr=.00009,temperature=1.,entropy=.002,anchor=.02,critic=.12,progress=0.,
                    gamma=.996,critic_mix=0.,initial=.2).items():
        p.add_argument('--'+k.replace('_','-'),type=float,default=v)
    main(p.parse_args())
