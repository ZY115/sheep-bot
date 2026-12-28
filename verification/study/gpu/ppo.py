"""Batched on-policy learning. All board sources are synthetic training assets.

The CUDA step exposes masked action features, legal actions and training rewards.
A separate synthetic seed block is used for greedy validation. A state from
the actor never carries a layout ID, seed, undisclosed suit or generator label.
"""
import argparse
import json
import math
from pathlib import Path
import time
import torch
from torch import nn
import torch.nn.functional as F
from cuda import Simulator, Kernel, HERE

A,D=64,80
DEVICE='cuda'


class Player(nn.Module):
    def __init__(self,context=False,plus=False,side=False,tactical=False,links=False,capacity=False,supply=False,district=False):
        super().__init__()
        if district and not capacity:raise ValueError('Neighborhoods require capacity inputs')
        self.first=nn.Linear(256 if district else 224 if tactical else 192 if side else 128 if plus else D,64)
        self.mid=nn.Linear(64,64)
        self.actor=nn.Linear(64,1)
        self.critic=nn.Sequential(nn.Linear(128,64),nn.SiLU(),nn.Linear(64,1))
        self.actor.weight.data.zero_()
        self.actor.bias.data.zero_()
        self.fuse=None
        if context:
            # Use the whole set of options to choose which local features
            # matter most. A zero matrix initially preserves the old actor.
            self.fuse=nn.Linear(64,64,bias=False)
            self.fuse.weight.data.zero_()
        # Simple height, congestion and immediate-triplet policy at initialization.
        w=torch.zeros(self.first.in_features)
        for k,v in {17:1.6,27:3.4,28:.1,31:.8,32:.6,34:-.4,40:5.4,42:.5,43:-.3,
                    48:.65,52:1.,53:1.4,54:4.,57:1.6,58:.5,61:1.4,62:.7,64:.25,
                    71:.8,72:1.8,74:1.7,78:4.5,79:5.}.items():
            w[k]=v
        self.register_buffer('prior',w)
        if supply:
            if not tactical or capacity or links:raise ValueError('Supply requires its own 32 inputs')
            self.register_buffer('supply',torch.ones((),dtype=torch.int32))
        if capacity:
            if not tactical or links:raise ValueError('Capacity requires 224 inputs without links')
            self.register_buffer('shield',torch.zeros(2))
        else:self.shield=None
        self.links=None
        if links:
            if not tactical:raise ValueError('Relative attention needs a tactical view')
            from messages import Messages
            self.links=Messages()

    def forward(self,x,mask,latent=False):
        if self.links is not None:
            edge=x[:,:,224:]
            x=x[:,:,:224]
        h=F.silu(self.first(x))
        z=F.silu(self.mid(h))
        raw=self.actor(z).squeeze(-1)+F.linear(x,self.prior[None]).squeeze(-1)
        feat=z*mask.unsqueeze(2)
        pooled=torch.cat((feat.sum(1)*.0625,feat.amax(1)),1)
        context=F.silu(self.critic[0](pooled))
        if self.fuse is not None:
            gate=.25*self.fuse(context).tanh()
            raw=raw+(z*gate[:,None,:]).sum(-1)
        if self.links is not None:raw=raw.float()+self.links(z,edge,mask)
        if self.shield is not None:
            miss=x[:,:,210:219].float()
            raw=raw.float()-self.shield[0]*(x[:,:,3]>=1.)*miss[:,:,:3].sum(2)-self.shield[1]*miss[:,:,3:].sum(2)
        logits=raw.float().masked_fill(~mask,-1.e8)
        value=self.critic[2](context).squeeze(1).float()
        return (logits,value,z) if latent else (logits,value)


def device_empty(*dims,dtype=torch.float32):
    return torch.empty(*dims,dtype=dtype,device=DEVICE)


class Arena:
    def __init__(self,sim,net,jitter=0.,augment=False,coach=None):
        self.sim=sim
        self.coach=coach
        if augment and sim.dim!=80:raise ValueError('Augmentation needs an 80-input actor')
        self.transform=Kernel((HERE/'augment.cu').read_bytes(),b'transform') if augment else None
        self.net=net
        self.jitter=jitter
        self.choice_trace=None
        self.temper=None
        self.prev=torch.zeros((sim.batch,),dtype=torch.int32,device=DEVICE)
        self.obs=device_empty(sim.batch,A,sim.dim)
        self.mask=device_empty(sim.batch,A)
        self.status=device_empty(sim.batch,4)

    @torch.no_grad()
    def step(self):
        b=self.sim.batch
        ids=torch.randint(len(self.sim.pool),(b,),device=DEVICE,dtype=torch.int32)
        self.sim.step(self.prev,ids,self.obs,self.mask,self.status)
        mask=self.mask.bool()
        if hasattr(self.sim,'restore'):self.sim.restore(self.obs,mask)
        if self.transform is not None:
            draw=torch.rand((b,64,10),device=DEVICE)
            self.transform.launch(b,64,self.obs,self.mask,draw)
        if self.jitter:
            # Imperfect posterior geometry. Perturb depth and inventory size at
            # training time, never the cards, tray, face labels, or legal mask.
            # A common scale per board plus some local jitter per position.
            x=self.obs
            amp=torch.rand_like(x[:,:1,0])*self.jitter
            scale=1.+amp*(2.*torch.rand_like(amp)-1.)
            x[:,:,0]*=scale
            depth=x[:,:,41]
            local=(2.*torch.rand_like(depth)-1.)*amp
            depth.copy_((depth*(1.+local)).clamp(min=.05))
            peak=depth.amax(1,keepdim=True)
            x[:,:,40].copy_(depth/peak)
            x[:,:,12].copy_(peak)
            x[:,:,42].copy_(depth==peak)
            x[:,:,74].copy_(x[:,:,40]*x[:,:,27])
            x.masked_fill_(~mask.unsqueeze(2),0)
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            logits,val=self.net(self.obs,mask)
        if self.temper is not None:logits=self.temper(logits)
        choose=(logits-torch.empty_like(logits).exponential_().log()).argmax(1)
        score=F.log_softmax(logits,1).gather(1,choose[:,None]).squeeze(1)
        self.prev.copy_(choose)
        if self.choice_trace is not None:
            from credit import continuation
            carry=continuation(F.softmax(logits,1),self.choice_trace)
            return self.obs.bfloat16(),mask,choose,score,val,carry,self.status
        if self.coach is not None:
            v,summary,hints=self.coach.observe(val)
            return self.obs.bfloat16(),mask,choose,score,v,summary,hints,self.status
        return self.obs.bfloat16(),mask,choose,score,val,self.status


@torch.no_grad()
def validate(sim,net,validation,n):
    pool=sim.pool
    old=sim.states
    sim.pool=validation
    sim.states=torch.empty_like(old)
    arena=Arena(sim,net)
    results=[]
    for start in range(0,n,sim.batch):
        reset=(torch.arange(sim.batch,device=DEVICE,dtype=torch.int32)+start)%len(validation)
        sim.states[:,0]=-1
        left=torch.full_like(reset,-1)
        err=torch.zeros((),device=DEVICE)
        for _ in range(286):
            sim.step(arena.prev,reset,arena.obs,arena.mask,arena.status)
            if hasattr(sim,'restore'):sim.restore(arena.obs,arena.mask.bool())
            logits,_=net(arena.obs,arena.mask.bool())
            arena.prev.copy_(logits.argmax(1))
            end=arena.status[:,0]!=0
            left=torch.where((left<0)&end,arena.status[:,1].int(),left)
            err+=arena.status[:,3].sum()+(arena.status[:,2]>A).float().sum()
        assert err.item()==0 and left.min().item()>=0
        results.append(left)
    sim.pool=pool
    sim.states=old
    left=torch.cat(results)[:n].float()
    return dict(wins=int((left==0).sum().item()),games=n,left=round(left.mean().item(),4))


def main(args):
    start=time.monotonic()
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=True
    print(torch.cuda.get_device_name(),torch.__version__,vars(args),flush=True)
    sim=Simulator(args.decks,args.batch,limit=args.limit,surface=args.surface,relaxed=args.relaxed,
                  plus=args.plus,sky=args.sky,tactical=args.tactical,links=args.links,quadrants=args.quadrants,
                  capacity=args.capacity,supply=args.supply,district=args.district)
    if args.height:
        if not args.sky:raise ValueError('Lift the visible graph only')
        # A frozen auxiliary model. Keep correction and policy separate so
        # either can be ablated without changing the other.
        from height import Estimator,FIELDS
        height=Estimator().cuda().eval().requires_grad_(False)
        height.load_state_dict(torch.load(args.height,weights_only=True,map_location='cuda'))
        chosen=[f for f in FIELDS if args.restore==2 or f in (12,40,41,42,43,44,74,83,87,96,97,98)
                or (args.restore==3 and f in (0,13))]
        fields=torch.tensor(chosen,device='cuda')
        keep=torch.tensor([FIELDS.index(i) for i in chosen],device='cuda')
        def restore(x,mask):
            pred=height(x[:,:,:192],mask,True).index_select(2,keep)
            values=x.index_select(2,fields)
            updated=values+args.gain*(pred-values)
            x.index_copy_(2,fields,updated*mask[:,:,None])
        sim.restore=restore
    validation=sim.load(args.test)
    net=Player(args.context,args.plus,args.sky,args.tactical,args.links,args.capacity,args.supply,args.district).cuda()
    if args.init:
        params=torch.load(args.init,weights_only=True,map_location='cuda')
        delta=net.first.in_features-params['first.weight'].size(1)
        if args.supply and 'supply' not in params:
            if delta!=32:raise ValueError('Initialize supply from public 192 inputs')
            params['supply']=net.supply.detach().clone()
        if args.capacity and 'shield' not in params:
            if delta!=32:raise ValueError('Initialize capacity from public 192 inputs')
            params['shield']=net.shield.detach().clone()
        if args.links and 'links.project.weight' not in params:
            params.update({'links.'+k:v for k,v in net.links.state_dict().items()})
        if delta>0:
            for key in ('first.weight','prior'):params[key]=F.pad(params[key],(0,delta))
        if args.context and 'fuse.weight' not in params:params['fuse.weight']=net.fuse.weight.detach().clone()
        net.load_state_dict(params)
    if args.relaxed:net.prior[18]+=args.capture
    if args.supply and args.reserve:raise ValueError('Reserve would read supply features')
    if args.capacity:
        if args.reserve:raise ValueError('Reserve reads different tactical columns')
        net.shield.copy_(torch.tensor([args.shield,args.caution],device=DEVICE))
    elif args.shield or args.caution:raise ValueError('Capacity features required')
    if args.district and (args.coach or (args.mix_partner and not args.team)):
        raise ValueError('Use a plain or fixed-mixture player with neighborhood features')
    if args.team and (not args.mix_partner or args.mix_delta or args.mix_init):
        raise ValueError('Pair fine-tuning needs a partner without a routing network')
    if args.anchor_loss and not args.team:raise ValueError('Pair anchor requires --team')
    if args.mix_partner:
        if not (args.init and args.capacity and args.sky and args.relaxed and args.height
                and args.restore==1 and args.gain==1. and args.capture==0 and not args.coach):
            raise ValueError('Mix requires a fixed public pair with matching inputs')
        from mixer import Mix
        secondary=Player(side=True).cuda()
        secondary.load_state_dict(torch.load(args.mix_partner,weights_only=True,map_location='cuda'))
        if not torch.equal(net.shield,params['shield']):
            raise ValueError('Cannot override the fixed player protection')
        if args.team:
            from partnership import Partnership
            net=Partnership(net,secondary,args.team,args.anchor_loss).cuda()
        else:net=Mix(net,secondary,args.mix_delta).cuda()
        if args.mix_init:
            router=torch.load(args.mix_init,weights_only=True,map_location='cuda')
            if not torch.equal(router['limit'],net.router.limit):
                raise ValueError('Action correction limit does not match the router')
            net.router.load_state_dict(router)
    elif args.mix_delta or args.mix_init:
        raise ValueError('Specify --mix-partner for an action correction or router')
    args.out.mkdir(exist_ok=False,parents=True)
    (args.out/'args.json').write_text(json.dumps(vars(args),default=str,indent=2))
    if args.handoff or args.opening or args.opening_partner:
        from handoff import attach
        validation=attach(sim,validation,args)
    b,t=args.batch,args.steps
    assert t*b%args.chunk==0 and args.check<=len(validation)
    if args.augment and (args.jitter or args.surface):raise ValueError('Use one geometry encoder')
    coach=None
    params=[p for p in net.parameters() if p.requires_grad]
    if args.coach:
        from coach import Coach
        coach=Coach(sim).cuda()
        params.extend(coach.parameters())
    elif args.aux:
        raise ValueError('Auxiliary predictions require --coach')
    env=Arena(sim,net,args.jitter,args.augment,coach)
    if args.sharp_share:
        from temper import Temper
        env.temper=Temper(args.sharp_share,args.sharp_temp)
    table=None
    if args.residual_center or args.choice_trace:
        if args.coach or not .75<=args.trace<=1:
            raise ValueError('Credit experiment requires a public critic and trace in [.75,1]')
        from credit import ResidualTable
        if args.residual_center:
            table=ResidualTable(len(sim.pool),args.residual_center)
            cohort=device_empty(t,b,2,dtype=torch.int32)
            variances=device_empty(2).zero_()
        if args.choice_trace:env.choice_trace=args.trace
    opt=torch.optim.AdamW(params,lr=args.lr,eps=1e-5,weight_decay=.001,fused=True)
    history=[]
    def checkpoint(it):
        metrics=validate(sim,net,validation,args.check)
        metrics.update(iteration=it,seconds=round(time.monotonic()-start,2))
        history.append(metrics)
        if args.team:net.save(args.out,it)
        elif args.mix_partner:
            torch.save(net.router.state_dict(),args.out/f'mix-{it}.pt')
            metrics['router']=net.router.save(args.out/f'mix-{it}.bin')
        else:
            torch.save(net.state_dict(),args.out/f'player-{it}.pt')
        (args.out/'report.json').write_text(json.dumps(history,indent=2))
        print('validation',metrics,flush=True)
    checkpoint(0)
    # Capture a complete step so the GPU can advance thousands of simultaneous
    # boards without synchronizing the CPU for each board or selected move.
    side=torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(4):env.step()
    torch.cuda.current_stream().wait_stream(side)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result=env.step()
    sim.states[:,0]=-1
    graph.replay()
    stash=[device_empty(t,*z.shape,dtype=z.dtype) for z in result]
    x,mask,chosen,old,values,*private,status=stash
    acc=torch.zeros(8,device=DEVICE)
    if coach is not None:training=torch.zeros(2,device=DEVICE)
    if args.tempo or args.reserve:
        from cadence import Cadence,unsupported
        pricing=Cadence(b,DEVICE)
    if args.reserve and not args.tactical:raise ValueError('Reserve shaping needs tactical inputs')
    begin=time.monotonic()
    for it in range(1,args.iterations+1):
        for k in range(t):
            if table is not None:cohort[k].copy_(sim.states[:,:2])
            for buf,cur in zip(stash[:-1],result[:-1]):
                buf[k].copy_(cur)
            graph.replay()
            status[k].copy_(result[-1])
        # Status refers to the last action, including the action causing a reset.
        end=status[:,:,0]
        rewards=end+args.alive
        if args.tempo:rewards+=args.tempo*(.70-pricing.price(x,chosen,end))
        if args.reserve:rewards-=args.reserve*unsupported(x,mask,chosen)
        boot=result[4]
        adv=torch.empty_like(values)
        last=0
        for k in reversed(range(t)):
            discount=args.gamma*(end[k]==0).float()
            reward=rewards[k]
            td=reward+discount*boot-values[k]
            # Discount the next residual at its own decision state, not
            # according to the probability of the move actually drawn.
            coeff=private[0][k+1] if args.choice_trace and k+1<t else args.trace
            last=td+coeff*discount*last
            adv[k]=last
            boot=values[k]
        target=values+adv
        valid=mask.sum(2)>1
        if table is not None:
            adjusted=table.adjust(adv,valid,cohort)
            variances+=torch.stack(((adv.square()*valid).sum(),(adjusted.square()*valid).sum()))
            adv=adjusted
        norm=(adv.square()*valid).sum()/valid.sum().clamp(min=1)
        adv=(adv/torch.sqrt(norm+1.e-6)).clamp(-6,6)*valid
        opt.param_groups[0]['lr']=args.lr*min(1.,it/25.)*(.15+.85*math.cos(.5*math.pi*it/args.iterations))
        for _ in range(args.epochs):
            for idx in torch.randperm(b*t,device=DEVICE).split(args.chunk):
                xm=x.flatten(0,1)[idx]
                legal=mask.flatten(0,1)[idx]
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    if coach is not None:logits,pred,z=net(xm,legal,True)
                    elif args.team:logits,pred,regularize=net(xm,legal,True)
                    else:logits,pred=net(xm,legal)
                if env.temper is not None:logits=env.temper(logits)
                lp=F.log_softmax(logits,1)
                action=chosen.flatten()[idx]
                logp=lp.gather(1,action[:,None]).squeeze(1)
                ratio=(logp-old.flatten()[idx]).clamp(-10,10).exp()
                a=adv.flatten()[idx]
                policy=-torch.minimum(a*ratio,a*ratio.clamp(.8,1.2)).mean()
                value=(pred-target.flatten()[idx]).square().mean()
                entropy=-(lp.exp()*lp).sum(1).mean()
                loss=policy+args.critic*value-args.entropy*entropy
                if args.team:loss=loss+regularize
                if coach is not None:
                    summary,hints=[data.flatten(0,1)[idx] for data in private]
                    privileged,forecast=coach.objectives(z,legal,pred,target.flatten()[idx],summary,hints,args.aux)
                    loss=loss+args.critic*privileged+args.aux*forecast
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(params,1.)
                opt.step()
        with torch.no_grad():
            if coach is not None:training+=torch.stack([privileged,forecast])
            acc+=torch.stack(((end>0).sum(),(end<0).sum(),status[:,:,1].sum(),status[:,:,3].sum(),
                              (status[:,:,2]>A).sum(),entropy,value,policy))
        if it%args.log==0 or it==args.iterations:
            if table is not None:
                print('batch baseline',it,round(float(variances[1]/variances[0].clamp(min=.000001)),6),flush=True)
                variances.zero_()
            elapsed=time.monotonic()-begin
            w,l,left,err,overflow,ent,val,pol=acc.tolist()
            if err or overflow or not math.isfinite(ent+val+pol):
                raise RuntimeError(acc)
            if coach is not None:
                report=(training/((it-1)%args.log+1)).tolist()
                if not math.isfinite(sum(report)):raise RuntimeError(report)
                print('coach',it,'privileged_mse',round(report[0],6),'aux_bce',round(report[1],6),flush=True)
                training.zero_()
            print('train',it,'episodes',int(w+l),'win',round(w/max(1,w+l),4),'left',
                  round(left/max(1,w+l),2),'entropy',round(ent/args.log,4),'v_loss',round(val/args.log,4),
                  'steps/s',int(b*t*args.log/elapsed),'memory_MB',torch.cuda.max_memory_allocated()//2**20,flush=True)
            acc.zero_()
            begin=time.monotonic()
        if it%args.save==0 or it==args.iterations:
            checkpoint(it)
            begin=time.monotonic()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--decks',type=Path,default=Path('out/study/decks.bin'))
    p.add_argument('--limit',type=int)
    p.add_argument('--jitter',type=float,default=0.)
    p.add_argument('--augment',action='store_true')
    p.add_argument('--surface',action='store_true')
    p.add_argument('--relaxed',action='store_true')
    p.add_argument('--capture',type=float,default=5.)
    p.add_argument('--context',action='store_true')
    p.add_argument('--plus',action='store_true')
    p.add_argument('--sky',action='store_true')
    p.add_argument('--quadrants',type=int,default=0,choices=range(17))
    p.add_argument('--tactical',action='store_true')
    p.add_argument('--links',action='store_true')
    p.add_argument('--capacity',action='store_true')
    p.add_argument('--district',action='store_true')
    p.add_argument('--supply',action='store_true')
    p.add_argument('--shield',type=float,default=0.)
    p.add_argument('--caution',type=float,default=0.)
    p.add_argument('--height',type=Path)
    p.add_argument('--restore',type=int,choices=(1,2,3),default=2)
    p.add_argument('--gain',type=float,default=1.)
    p.add_argument('--test',type=Path,default=Path('out/study/check.bin'))
    p.add_argument('--init',type=Path)
    p.add_argument('--mix-partner',type=Path)
    p.add_argument('--choice-trace',action='store_true')
    p.add_argument('--residual-center',type=float,default=0.)
    p.add_argument('--team',choices=('primary','partner','both'))
    p.add_argument('--anchor-loss',type=float,default=0.)
    p.add_argument('--handoff',type=int,default=0)
    p.add_argument('--opening',type=Path)
    p.add_argument('--opening-partner',type=Path)
    p.add_argument('--sharp-share',type=float,default=0.)
    p.add_argument('--sharp-temp',type=float,default=.30)
    p.add_argument('--mix-init',type=Path,help='Warm-start a router, with a new optimizer and trajectories')
    p.add_argument('--mix-delta',type=float,default=0.)
    p.add_argument('--batch',type=int,default=1024)
    p.add_argument('--steps',type=int,default=32)
    p.add_argument('--chunk',type=int,default=4096)
    p.add_argument('--check',type=int,default=4096)
    p.add_argument('--iterations',type=int,default=3000)
    p.add_argument('--save',type=int,default=250)
    p.add_argument('--log',type=int,default=25)
    p.add_argument('--epochs',type=int,default=2)
    p.add_argument('--seed',type=int,default=8420049)
    p.add_argument('--lr',type=float,default=.0015)
    p.add_argument('--critic',type=float,default=1.)
    p.add_argument('--coach',action='store_true')
    p.add_argument('--aux',type=float,default=0.)
    p.add_argument('--entropy',type=float,default=.006)
    p.add_argument('--gamma',type=float,default=.996)
    p.add_argument('--trace',type=float,default=.95)
    p.add_argument('--alive',type=float,default=.002)
    p.add_argument('--tempo',type=float,default=0.)
    p.add_argument('--reserve',type=float,default=0.)
    main(p.parse_args())
