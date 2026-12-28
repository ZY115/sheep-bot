"""Longer PPO runs, balanced by initial inventory and stratified by phase.

Use only the growth corpus. Training starts can be drawn from a curriculum
of disjoint packs. The fixed validation pool always uses a disjoint game ID.
Averages of the policy weights reduce the greedy policy's near-tie variance.
"""
from policy_update import (Atlas,Camera,Arena,restore,export,WORK,Path,HERE,sha,sha256,
                           DEV,play,parity,optimize,measure,
                           sys,argparse,torch,perf_counter,copy,math,subprocess,json)
import gc


class Prefixes:
    def __init__(self,pool,a):
        meta=pool.frames[:,35:50].view(torch.int16)
        used=pool.frames[:,0]%20!=19
        initial=meta[pool.opening,1]
        if a.grant:used=used&(initial[pool.frames[:,0]-pool.start]==a.grant)
        self.available=[]
        self.fractions=(a.open,a.after,a.crisis,a.first,1-a.open-a.after-a.crisis-a.first)
        for mark in [(pool.frames[:,1]==0),
                     (meta[:,5]>=42)&(meta[:,0]>=2)&((meta[:,1]&1)==0),
                     (meta[:,7]<0)|(meta[:,7]>=1000),
                     (meta[:,5]>=48)&(meta[:,0]>=3)&((meta[:,1]&1)==1),
                     meta[:,5]>=36]:
            self.available.append(pool.index[used&mark])
        self.pool=pool
        assert all(len(x)>0 for x in self.available) and min(self.fractions)>=-1e-8

    def sample(self,a):
        k=a.batch//2
        group=[]
        for rows,h in zip(self.available,self.fractions):
            n=int(k*h) if len(group)<4 else k-sum(len(t) for t in group)
            group.append(rows[torch.randint(len(rows),(n,),device=DEV)])
        prefix=torch.cat(group)
        order=self.pool.frames[prefix,37].argsort(stable=True)
        base=prefix[order].repeat_interleave(2)
        key=torch.randint(1,2**31-1,(k,),device=DEV,dtype=torch.int32).repeat_interleave(2)
        if a.mix:
            regime=2*(torch.rand(k,device=DEV)<a.mix).int().repeat_interleave(2)
        else:regime=torch.zeros_like(key)
        return base,key,regime


def compact_validation(pool,a):
    # Only keep the openings and the corresponding decks. The public action
    # model never sees the prefix labels. No shuffle can precede an opening.
    idx=pool.opening
    grants=pool.frames[idx,35:36].contiguous().view(torch.int16)[:,1]
    ok=pool.decks[:,0]%20==19
    if a.grant:ok=ok&(grants==a.grant)
    take=ok.nonzero()[:,0][:a.check]
    valid=argparse.Namespace()
    valid.frames=pool.frames[idx[take]].clone()
    valid.decks=pool.decks[take].clone()
    roots=torch.arange(len(take),device=DEV,dtype=torch.int32)
    valid.frames[:,0]=roots
    valid.decks[:,0]=roots
    assert (valid.frames[:,1]==0).all() and len(take)>0
    streams=(pool.decks[take,0].repeat_interleave(a.worlds)*14581+
             torch.arange(a.worlds,device=DEV,dtype=torch.int32).repeat(len(take))*719203+39781)
    return valid,roots.repeat_interleave(a.worlds),streams


def load(a,p):
    return Atlas(a.src,p,p+a.span)


@torch.no_grad()
def average(dst,src,beta):
    for v,u in zip(dst.parameters(),src.parameters()):v.lerp_(u,1-beta)


def train(a):
    assert __debug__ and sys.platform=='win32' and torch.cuda.is_available()
    assert a.name.isalnum() and a.batch%2==0 and 0<=a.paired<=1 and 0<=a.gae<=1
    assert 0<=a.begin and a.span>0 and a.blocks>=1 and a.begin+a.span*a.blocks<=120
    assert 0<=a.ema<1 and 0<=a.mix<=1 and 0<a.temperature and 0<a.clip<1
    t=perf_counter()
    dest=WORK/a.name;dest.mkdir()
    torch.set_num_threads(1);torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32=True
    pool=load(a,a.begin)
    group=Prefixes(pool,a)
    valid,held,streams=compact_validation(pool,a)
    if a.prospect:
        from prospect_cuda import Preview,Simulation,restore_deep
        camera=Preview();sim=Simulation(a.batch);loader=restore_deep
    else:
        camera=Camera();sim=Arena(a.batch);loader=restore
    net,parent=loader(a.parent)
    assert parent['camera']==camera.key
    net.eval()
    ema=copy.deepcopy(net).eval().requires_grad_(False)
    if a.anchor_model:
        origin,origin_meta=loader(a.anchor_model)
        assert origin_meta['camera']==camera.key
        baseline=origin.eval().requires_grad_(False)
    else:baseline=copy.deepcopy(ema);origin_meta=parent
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.01,fused=True)
    price=torch.tensor([a.win,(1-a.win)*.65,(1-a.win)*.35],device=DEV)
    cfg=dict(args=vars(a),data=[pool.digest],camera=camera.key,sim=sha256(sim.source).hexdigest(),
             code=sha(Path(__file__)),generator=sha(HERE/'policy_update.py'),game=sha(HERE/'gpu_judge.py'),
             architecture=sha(HERE/'actor_train.py'),anchor=origin_meta['weights'],
             parent=parent['weights'],device=torch.cuda.get_device_name(),torch=str(torch.__version__),
             head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    if a.prospect:
        cfg.update(width_input=256,projection=sha(HERE/'prospect_cuda.py'))
    cfg['args']=dict(cfg['args'],width=parent['args']['width'],dropout=parent['args']['dropout'])
    def check(policy):
        result=measure(policy,valid,held,streams,sim,a)
        for field in ('normal','revive'):
            if not result[field][0]:result[field][2]=None
        return result
    initial=check(ema)
    print('baseline',initial,flush=True)
    best=initial['score'];chosen=copy.deepcopy(ema);cfg.update(initial=initial,selected=0)
    trace=[];steps=0;now=perf_counter();block=0
    for i in range(1,a.rounds+1):
        target=(i-1)*a.blocks//a.rounds
        if block!=target:
            del pool,group
            gc.collect();torch.cuda.empty_cache()
            block=target
            pool=load(a,a.begin+block*a.span)
            group=Prefixes(pool,a)
            cfg['data'].append(pool.digest)
        opt.param_groups[0]['lr']=a.lr*min(.28+i/10,1.)*(.25+.75*math.cos(math.pi*i/(2*a.rounds))**2)
        game=play(sim,pool,net,*group.sample(a),a,price)
        if i==1 or i==(block*a.rounds+a.blocks-1)//a.blocks+1:parity(camera,net,game,a)
        record=optimize(camera,net,baseline,opt,game,a)
        average(ema,net,min(1.-1./(1+i),a.ema))
        steps+=record['length']
        del game
        record['step']=i
        if i%a.validate==0 or i==a.rounds:
            result=check(ema)
            record['valid']=result
            if result['score']>best:
                best=result['score'];cfg['selected']=i;chosen=copy.deepcopy(ema)
                torch.save(chosen.state_dict(),dest/'checkpoint.pt')
            print('valid',i,result,'chosen',cfg['selected'],flush=True)
        record['seconds']=perf_counter()-now
        trace.append(record)
        if i%4==0 or i<=2:
            print(i,steps,*[round(record[k],6)for k in ('anchor_kl','old_kl','entropy','clipped','disagreement','seconds')],flush=True)
    torch.save(chosen.state_dict(),dest/'actor.pt')
    export(chosen,dest/'net.bin')
    torch.save(net.state_dict(),dest/'final.pt')
    cfg.update(weights=sha(dest/'actor.pt'),export=sha(dest/'net.bin'),last=sha(dest/'final.pt'),
               history=trace,steps=steps,seconds=perf_counter()-t,peak_mib=round(torch.cuda.max_memory_allocated()/2**20))
    (dest/'fit.json').write_text(json.dumps(cfg,sort_keys=True,indent=2,allow_nan=False)+'\n',newline='\n')
    print('selected',cfg['selected'],cfg['weights'],flush=True)


def parser():
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--parent',default='swiftLong')
    p.add_argument('--anchor-model')
    p.add_argument('--prospect',action='store_true')
    p.add_argument('--src',default='walks')
    p.add_argument('--grant',type=int,choices=[0,7,15],default=0)
    p.add_argument('--begin',type=int,default=0)
    p.add_argument('--span',type=int,default=24)
    p.add_argument('--blocks',type=int,default=1)
    p.add_argument('--batch',type=int,default=4096)
    p.add_argument('--minibatch',type=int,default=4096)
    p.add_argument('--rounds',type=int,default=256)
    p.add_argument('--passes',type=int,default=2)
    p.add_argument('--lr',type=float,default=.000065)
    p.add_argument('--seed',type=int,default=194827)
    p.add_argument('--clip',type=float,default=.15)
    p.add_argument('--paired',type=float,default=.20)
    p.add_argument('--gae',type=float,default=.965)
    p.add_argument('--anchor',type=float,default=.025)
    p.add_argument('--temperature',type=float,default=.85)
    p.add_argument('--value',type=float,default=.22)
    p.add_argument('--entropy',type=float,default=.0015)
    p.add_argument('--win',type=float,default=.78)
    p.add_argument('--open',type=float,default=.13)
    p.add_argument('--after',type=float,default=.21)
    p.add_argument('--crisis',type=float,default=.13)
    p.add_argument('--first',type=float,default=.30)
    p.add_argument('--mix',type=float,default=0.)
    p.add_argument('--ema',type=float,default=.80)
    p.add_argument('--shield',action='store_true')
    p.add_argument('--validate',type=int,default=16)
    p.add_argument('--check',type=int,default=2000)
    p.add_argument('--worlds',type=int,default=3)
    return p


if __name__=='__main__':train(parser().parse_args())
