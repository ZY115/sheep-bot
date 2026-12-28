"""Public-information policy improvement in a CUDA training judge.

Each sampled prefix is duplicated. Two independent action streams play on
the same hidden assignment, with a common permutation if they shuffle. The
other copy's outcome is an action-independent control variate. After play we
re-project the stored observations, never train on raw simulator states.
"""
from gpu_judge import *
from actor_train import export
import torch.nn.functional as F
import math,copy,subprocess


def reward(left):
    return torch.stack([(left==0).float(),torch.exp(-left/42),torch.exp(-left/110)],-1)


def apply(net,c,x,map,a):
    legal=map!=OUT
    if a.shield:
        # Never opt into six different symbols if a safer legal action remains.
        alt=legal&(x[:,:,107]==0)
        legal=torch.where(alt.any(1,keepdim=True),alt,legal)
    z,v=net(c,x,legal)
    return z/a.temperature,v


class Starts:
    def __init__(self,pool):
        self.pool=pool
        self.open=pool.opening[pool.decks[:,0]%20!=19]
        h=pool.frames[:,35:50].view(torch.int16)
        used=pool.frames[:,0]%20!=19
        self.middle=pool.index[used&(h[:,5]>=48)&(h[:,0]>=2)]
        self.contact=pool.index[used&(h[:,5]>=48)&(h[:,0]>=3)&((h[:,1]&1)==0)]
        self.crisis=pool.index[used&((h[:,7]<0)|(h[:,7]>=1000))]
        assert min(len(x)for x in [self.open,self.middle,self.contact,self.crisis])>0

    def sample(self,num,a):
        def grab(k,m):
            return k[torch.randint(len(k),(m,),device=DEV)]
        k=num//2
        opening=int(k*a.open);contact=int(k*a.after);resource=int(k*a.crisis)
        middle=k-opening-contact-resource
        assert middle>=0
        root=torch.cat([grab(self.open,opening),grab(self.contact,contact),grab(self.middle,middle),grab(self.crisis,resource)])
        order=self.pool.frames[root,37].argsort(stable=True)
        base=root[order].repeat_interleave(2)
        key=torch.randint(1,2**31-1,(k,),device=DEV,dtype=torch.int32).repeat_interleave(2)
        if a.mix:
            regime=2*(torch.rand(k,device=DEV)<a.mix).int().repeat_interleave(2)
        else:regime=torch.zeros_like(key)
        return base,key,regime


@torch.no_grad()
def play(sim,atlas,model,roots,seeds,regimes,a,price):
    b=len(roots)
    idx=sim.open(atlas,roots,seeds,regimes)
    picks=torch.full_like(idx,IDLE)
    # Only reserve the state representation, not all per-action tensors.
    # Full teacher trajectories are bounded by 352 taps plus item overhead.
    steps=376
    states=torch.empty((steps,b,56),dtype=torch.int32,device=DEV)
    scores=torch.zeros((steps+1,b),device=DEV)
    logp=torch.zeros((steps,b),device=DEV)
    labels=torch.zeros((steps,b),device=DEV,dtype=torch.int32)
    for j in range(steps):
        c,x,m=sim.step(idx,picks)
        if j%16==15:
            sim.test(b)
            active=sim.scores[idx,0]==0
            idx=idx[active]
            if len(idx)==0:break
            c,x,m=c[active],x[active],m[active]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            z,v=apply(model,c,x,m,a)
        # Sample independently across the two copies, including the first move.
        draw=torch.empty_like(z).exponential_()
        selected=(z-draw.clamp(min=1e-20).log()).argmax(1)
        picks=m.gather(1,selected[:,None])[:,0].contiguous()
        scores[j,idx.long()]=v[:,:3].sigmoid()@price
        logp[j,idx.long()]=z.log_softmax(1).gather(1,selected[:,None])[:,0]
        labels[j,idx.long()]=selected.int()
        states[j,idx.long()]=sim.states[idx,444:500]
    sim.test(b)
    r=sim.scores[:b]
    assert (r[:,0]>0).all() and (r[:,0]<=2).all() and (r[:,2]<steps).all()
    # Future shuffle assignments reside in the judge. A frame before the wash
    # uses the unshuffled colors, because only f.mixed can switch maps.
    decks=sim.states[:b,:444].contiguous().clone()
    decks[:,0]=sim.ix[:b]
    duration=r[:,2].long()
    y=reward(r[:,1].float())
    price_end=y@price
    peer=price_end[torch.arange(b,device=DEV)^1]
    pair=price_end-peer
    t=int(duration.max())
    mask=torch.arange(t,device=DEV)[:,None]<duration
    advantage=torch.empty_like(scores[:t])
    tail=price_end
    for j in range(t-1,-1,-1):
        ev=scores[j]
        current=tail-ev
        advantage[j]=(1-a.paired)*current+a.paired*pair
        tail=torch.where(mask[j],ev+a.gae*current,price_end)
    clock,episodes=mask.nonzero(as_tuple=True)
    frames=states[clock,episodes]
    frames[:,0]=episodes.int()
    dif=advantage[clock,episodes]
    dif=(dif-dif.mean())/dif.std().clamp(min=.025)
    length=(duration[episodes]-clock).float()
    hits=(length[:,None]>=torch.tensor([12,32,64],device=DEV)).float()
    target=torch.cat((y[episodes],torch.maximum(y[episodes,:1],hits)),1)
    stats=dict(length=len(frames),reward=float(price_end.mean()),disagreement=float(pair.abs().mean()),
               complete=float(y[:,0].mean()),terminal=int(r[:,7].sum()))
    return decks,frames,labels[clock,episodes].long(),logp[clock,episodes],dif,target,stats


@torch.no_grad()
def measure(model,pool,roots,keys,sim,a):
    out=[]
    for j in range(0,len(roots),a.batch):
        root=roots[j:j+a.batch]
        streams=keys[j:j+a.batch]
        # Use the same unmodified greedy player at every checkpoint.
        y=sim.play(pool,model,root,streams,torch.zeros_like(root))
        out.append(y)
    result=torch.cat(out)
    assert (result[:,0]!=0).all()
    score=(reward(result[:,1].float())@torch.tensor([.70,.20,.10],device=DEV)).mean()
    def stats(k):
        ok=result[:,5]==k
        return [int(ok.sum()),int((result[ok,1]==0).sum()),round(float(result[ok,1].float().mean()),3)]
    return dict(score=float(score),all=int((result[:,1]==0).sum()),normal=stats(7),revive=stats(15),
                irreversible=int(result[:,7].sum()),steps=int(result[:,2].sum()))


def optimize(camera,model,old,optimizer,game,a):
    decks,frames,choice,logp,adv,target,stats=game
    metric=[];fails=[]
    for epoch in range(a.passes):
        order=torch.randperm(len(frames),device=DEV,dtype=torch.int32)
        for ix in order.split(a.minibatch):
            c,x,m,err=camera.raw(decks,frames,ix)
            j=choice[ix]
            ok=(m!=OUT)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                z,v=apply(model,c,x,m,a)
                with torch.no_grad():
                    frozen,_=apply(old,c,x,m,a)
            lp=z.log_softmax(1)
            log=lp.gather(1,j[:,None])[:,0]
            delta=log-logp[ix]
            ratio=delta.clamp(-5,5).exp()
            oldp=frozen.log_softmax(1)
            anchor=(oldp.exp()*(oldp-lp)).sum(1)
            entropy=-(lp.exp()*lp).sum(1)
            usable=ok.sum(1)>1
            bias=adv[ix]
            pp=torch.minimum(ratio*bias,ratio.clamp(1-a.clip,1+a.clip)*bias)
            objective=((-pp+a.anchor*anchor-a.entropy*entropy)*usable).mean()
            auxiliary=F.binary_cross_entropy_with_logits(v,target[ix])
            loss=objective+a.value*auxiliary
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),.6)
            optimizer.step()
            fails.append(((err!=0)|(log<-9999.)|~torch.isfinite(log)).sum())
            metric.append(torch.stack([loss.detach(),anchor.mean().detach(),entropy.mean().detach(),
                         (ratio.detach()-1-delta.detach()).mean(),((ratio.detach()-1).abs()>=a.clip).float().mean()]))
    assert int(torch.stack(fails).sum())==0
    values=torch.stack(metric).mean(0).tolist()
    assert all(math.isfinite(k) for k in values)
    stats.update(zip(['loss','anchor_kl','entropy','old_kl','clipped'],values))
    return stats


@torch.no_grad()
def parity(camera,model,game,a):
    d,f,choice,logp,_,_,_=game
    errors=[]
    for ids in torch.arange(len(f),device=DEV,dtype=torch.int32).split(2048):
        c,x,m,err=camera.raw(d,f,ids)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            z,_=apply(model,c,x,m,a)
        actual=z.log_softmax(1).gather(1,choice[ids,None])[:,0]
        errors.append(torch.stack([(actual-logp[ids]).abs(),err.float().abs()],1))
    err=torch.cat(errors)
    mx=err.amax(0).tolist()
    print('reconstructed policy log probability errors',mx,'mean',float(err[:,0].mean()),flush=True)
    # Batch sizes can change the final bfloat16 rounding of a matmul.
    assert mx[1]==0 and mx[0]<.35 and float(err[:,0].mean())<.004


def train(a):
    assert __debug__ and sys.platform=='win32' and torch.cuda.is_available()
    assert a.name.isalnum() and a.batch%2==0 and 0<=a.paired<=1 and 0<=a.gae<=1
    dest=WORK/a.name;dest.mkdir()
    torch.set_num_threads(1);torch.manual_seed(a.seed)
    start=perf_counter()
    torch.backends.cuda.matmul.allow_tf32=True
    pool=Atlas(a.src,0,a.count)
    camera=Camera();sim=Arena(a.batch)
    net,parent=restore(a.parent)
    assert parent['camera']==camera.key
    # Keep dropout disabled. On-policy reconstruction must be identical.
    net.eval();baseline=copy.deepcopy(net).eval().requires_grad_(False)
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.01,fused=True)
    starts=Starts(pool)
    price=torch.tensor([.70,.20,.10],device=DEV)
    root=pool.opening[pool.decks[:,0]%20==19]
    held=root[:a.check].repeat_interleave(a.worlds)
    streams=torch.arange(len(held),device=DEV,dtype=torch.int32)*719203+39781
    cfg=dict(args=vars(a),data=pool.digest,camera=camera.key,sim=sha256(sim.source).hexdigest(),
             code=sha(Path(__file__)),game=sha(HERE/'gpu_judge.py'),architecture=sha(HERE/'actor_train.py'),
             parent=parent['weights'],device=torch.cuda.get_device_name(),torch=str(torch.__version__),
             head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    cfg['args']=dict(cfg['args'],width=parent['args']['width'],dropout=parent['args']['dropout'])
    initial=measure(net,pool,held,streams,sim,a)
    print('baseline',initial,flush=True)
    best=initial['score'];chosen=copy.deepcopy(net);cfg.update(initial=initial,selected=0)
    trace=[];steps=0;now=perf_counter()
    for i in range(1,a.rounds+1):
        opt.param_groups[0]['lr']=a.lr*min(.25+i/6,1.)*(.3+.7*math.cos(math.pi*i/(2*a.rounds))**2)
        game=play(sim,pool,net,*starts.sample(a.batch,a),a,price)
        if i==1:parity(camera,net,game,a)
        record=optimize(camera,net,baseline,opt,game,a)
        steps+=record['length']
        del game
        record['step']=i
        if i%a.validate==0 or i==a.rounds:
            result=measure(net,pool,held,streams,sim,a)
            record['valid']=result
            if result['score']>best:
                best=result['score'];cfg['selected']=i;chosen=copy.deepcopy(net)
            print('valid',i,result,'chosen',cfg['selected'],flush=True)
        record['seconds']=perf_counter()-now
        trace.append(record)
        print(i,steps,*[round(record[k],6)for k in ('anchor_kl','old_kl','entropy','clipped','disagreement','seconds')],flush=True)
    torch.save(chosen.state_dict(),dest/'actor.pt')
    export(chosen,dest/'net.bin')
    torch.save(net.state_dict(),dest/'final.pt')
    cfg.update(weights=sha(dest/'actor.pt'),export=sha(dest/'net.bin'),last=sha(dest/'final.pt'),
               history=trace,steps=steps,seconds=perf_counter()-start,peak_mib=round(torch.cuda.max_memory_allocated()/2**20))
    (dest/'fit.json').write_text(json.dumps(cfg,sort_keys=True,indent=2)+'\n',newline='\n')
    print('selected',cfg['selected'],cfg['weights'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--parent',default='swiftLong')
    p.add_argument('--src',default='walks')
    p.add_argument('--count',type=int,default=24)
    p.add_argument('--batch',type=int,default=4096)
    p.add_argument('--minibatch',type=int,default=3072)
    p.add_argument('--rounds',type=int,default=96)
    p.add_argument('--passes',type=int,default=2)
    p.add_argument('--lr',type=float,default=.000075)
    p.add_argument('--seed',type=int,default=38263)
    p.add_argument('--clip',type=float,default=.15)
    p.add_argument('--paired',type=float,default=.25)
    p.add_argument('--gae',type=float,default=.965)
    p.add_argument('--anchor',type=float,default=.08)
    p.add_argument('--temperature',type=float,default=.8)
    p.add_argument('--value',type=float,default=.20)
    p.add_argument('--entropy',type=float,default=.002)
    p.add_argument('--open',type=float,default=.12)
    p.add_argument('--after',type=float,default=.26)
    p.add_argument('--crisis',type=float,default=.12)
    p.add_argument('--mix',type=float,default=0.)
    p.add_argument('--shield',action='store_true')
    p.add_argument('--validate',type=int,default=8)
    p.add_argument('--check',type=int,default=1920)
    p.add_argument('--worlds',type=int,default=2)
    train(p.parse_args())
