"""On-policy actor adaptation from openings with imperfect public recognition.

No suffix, teacher target, future shuffle or initial hidden count is an input to
the policy. The same observation filter is used during play and reconstruction.
Validation is always by disjoint deal, with each availability regime reported.
"""
from aperture import Field,openings,model,Preview,ct,sha,sha256,sys,json,torch,WORK,HERE,DEV
from reinforce import (Camera,parser,average,copy,measure,play,parity,optimize,export,
                       math,subprocess,perf_counter,Path)
from types import SimpleNamespace
import numpy as np


def camera(sim,rich):
    view=(Preview if rich else Camera).__new__(Preview if rich else Camera)
    node=sim.module
    k=type(node).__new__(type(node))
    k.__dict__.update(node.__dict__)
    k.kernel=ct.c_void_p()
    k.check(k.cu.cuModuleGetFunction(ct.byref(k.kernel),node.module,b'encode'))
    view.kernel=k
    view.src=sim.source
    view.key=sha256(sim.source).hexdigest()
    return view


def validation(pool,a):
    roots=torch.arange(len(pool.frames),device=DEV,dtype=torch.int32)
    chosen=roots[pool.decks[:,0]%20==19]
    if a.validate_focus:
        allowed=torch.tensor(np.isin(pool.groups,a.focus_groups),device=DEV)
        chosen=chosen[allowed[chosen]]
    chosen=chosen[:a.check]
    assert len(chosen)>0
    origins=pool.decks[chosen,0]
    valid=SimpleNamespace(frames=pool.frames[chosen].clone(),decks=pool.decks[chosen].clone())
    index=torch.arange(len(chosen),device=DEV,dtype=torch.int32)
    valid.decks[:,0]=index
    valid.frames[:,0]=index
    keys=(origins.repeat_interleave(a.worlds)*431193+
          torch.arange(a.worlds,device=DEV,dtype=torch.int32).repeat(len(chosen))*141701+583297)
    return valid,index.repeat_interleave(a.worlds),keys


def sample(pool,train,a,sim):
    k=a.batch//2
    sim.prepare(pool,a.grant or 7)
    if not a.grant:
        stock=pool.frames[:,35:36].view(torch.int16)
        stock[:,1]+=8*(torch.rand(len(pool.frames),device=DEV)<a.life_fraction).short()
    indices=train[torch.randint(len(train),(k,),device=DEV)]
    roots=indices.repeat_interleave(2)
    seeds=torch.randint(1,2**31-1,(k,),device=DEV,dtype=torch.int32).repeat_interleave(2)
    regimes=torch.zeros_like(roots)
    if a.mix:regimes=2*(torch.rand(k,device=DEV)<a.mix).int().repeat_interleave(2)
    return roots,seeds,regimes


def thin(game,a):
    # Keep all near-capacity decisions. On uncrowded positions choose a
    # random subset independent of the choice or how the game finished.
    d,f,choice,logp,adv,target,stats=game
    slots=f[:,35]&65535
    keep=(slots>=a.focus)|(torch.rand(len(f),device=DEV)<a.ordinary)
    stats['trained']=int(keep.sum())
    return d,f[keep],choice[keep],logp[keep],adv[keep],target[keep],stats


def train(a,provider=openings,provenance=None):
    assert sys.platform=='win32' and __debug__ and torch.cuda.is_available()
    assert a.name.isalnum() and a.batch%2==0 and 0<=a.paired<=1 and 0<=a.gae<=1
    assert 0<=a.begin and a.span>0 and a.blocks>=1 and a.begin+a.span*a.blocks<=120
    assert 0<=a.ema<1 and 0<=a.mix<=1 and 0<a.temperature and 0<a.clip<1
    assert 0<a.ordinary<=1 and 0<=a.life_fraction<=1 and len(set(a.modes))<=4
    dest=WORK/a.name;dest.mkdir()
    torch.set_num_threads(1);torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32=True
    net,parent=model(a.parent)
    net.requires_grad_(True).eval()
    rich=len(net.am)==256
    ema=copy.deepcopy(net).eval().requires_grad_(False)
    old,origin=model(a.anchor_model or a.parent)
    assert len(old.am)==len(net.am)
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,fused=True,weight_decay=.01)
    sims={k:Field(a.batch,rich,k,a.forget)for k in dict.fromkeys(a.modes)}
    views={k:camera(v,rich)for k,v in sims.items()}
    cfg=dict(args=dict(vars(a),width=parent['args']['width'],dropout=parent['args']['dropout']),
             width_input=len(net.am),camera=parent['camera'],sim={k:v.key for k,v in views.items()},
             data=[],anchor=origin['weights'],parent=parent['weights'],
             code=sha(Path(__file__)),modules={n:sha(HERE/n) for n in
             ['policy_update.py','actor_train.py','prospect_cuda.py','aperture.py','gpu_judge.py','reinforce.py']},
             head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
             device=torch.cuda.get_device_name(),torch=str(torch.__version__))
    if provenance is not None:cfg["loader"]=provenance
    def load(j):
        lo=a.begin+j*a.span
        pool=provider(a.src,lo,lo+a.span)
        cfg['data'].extend(pool.data)
        ids=torch.arange(len(pool.frames),device=DEV,dtype=torch.int32)
        eligible=ids[pool.decks[:,0]%20!=19]
        if a.focus_groups:
            # Sampling may be stratified by family. No label, sampling weight,
            # index or family-specific prior is given to the actor.
            assert set(a.focus_groups)<=set(pool.groups.tolist())
            target=torch.tensor(np.isin(pool.groups,a.focus_groups),device=DEV)
            extra=eligible[target[eligible]]
            eligible=torch.cat([eligible,extra.repeat(a.bonus)])
        return pool,eligible
    pool,fit=load(0)
    valid,held,keys=validation(pool,a)
    gates=(a.grant,) if a.grant else (7,15)
    def check(actor):
        value=0.;history={}
        for k,sim in sims.items():
            for grant in gates:
                sim.prepare(valid,grant)
                r=measure(actor,valid,held,keys,sim,a)
                group=r['revive' if grant==15 else 'normal']
                assert group[0]==len(held)
                history[k+'_'+str(grant)]=[group[1],group[2],r['irreversible'],r['score']]
                value+=r['score']*a.modes.count(k)
        return dict(score=value/len(gates)/len(a.modes),count=len(held),groups=history)
    initial=check(ema)
    print('baseline',initial,flush=True)
    cfg.update(initial=initial,selected=0)
    chosen=copy.deepcopy(ema);best=initial['score']
    price=torch.tensor([a.win,(1-a.win)*.65,(1-a.win)*.35],device=DEV)
    start=perf_counter();records=[];played=updates=block=0
    checked=set()
    for i in range(1,a.rounds+1):
        tag=a.modes[(i-1)%len(a.modes)]
        sim=sims[tag];view=views[tag]
        target=(i-1)*a.blocks//a.rounds
        if target!=block:
            block=target
            pool,fit=load(block)
        opt.param_groups[0]['lr']=a.lr*min(.28+i/10,1.)*(.25+.75*math.cos(math.pi*i/(2*a.rounds))**2)
        rollout=play(sim,pool,net,*sample(pool,fit,a,sim),a,price)
        if tag not in checked:
            parity(view,net,rollout,a)
            checked.add(tag)
        metrics=optimize(view,net,old,opt,thin(rollout,a),a)
        del rollout
        average(ema,net,min(1.-1./(1+i),a.ema))
        metrics.update(mode=tag,round=i)
        played+=metrics['length']
        updates+=metrics['trained']
        if i%a.validate==0 or i==a.rounds:
            result=check(ema);metrics['valid']=result
            if result['score']>best:
                best=result['score'];cfg['selected']=i;chosen=copy.deepcopy(ema)
                torch.save(chosen.state_dict(),dest/'checkpoint.pt')
            print('valid',i,result,'selected',cfg['selected'],flush=True)
        metrics['seconds']=perf_counter()-start
        records.append(metrics)
        if i%4==0 or i<3:
            print(i,tag,played,updates,*[round(metrics[n],6)for n in
                  ('reward','anchor_kl','old_kl','disagreement','seconds')],flush=True)
    torch.save(chosen.state_dict(),dest/'actor.pt')
    torch.save(net.state_dict(),dest/'final.pt')
    export(chosen,dest/'net.bin')
    cfg.update(history=records,seconds=perf_counter()-start,steps=played,updates=updates,
               weights=sha(dest/'actor.pt'),export=sha(dest/'net.bin'),last=sha(dest/'final.pt'),
               peak_mib=round(torch.cuda.max_memory_allocated()/2**20))
    (dest/'fit.json').write_text(json.dumps(cfg,sort_keys=True,indent=2,allow_nan=False)+'\n',newline='\n')
    print('selected',cfg['selected'],cfg['weights'],flush=True)


def settings():
    p=parser()
    p.add_argument('--modes',nargs='+',default=['default','strict'])
    p.add_argument('--life-fraction',type=float,default=.5)
    p.add_argument('--focus',type=int,default=3)
    p.add_argument('--ordinary',type=float,default=.42)
    p.add_argument('--focus-groups',nargs='+',default=[])
    p.add_argument('--bonus',type=int,default=3)
    p.add_argument('--validate-focus',action='store_true')
    p.add_argument('--forget',action='store_true')
    return p


if __name__=='__main__':
    train(settings().parse_args())
