"""Imitation warm start with explicit successor features, checked by blind play."""
from prospect_cuda import (Atlas,Preview,Simulation,Deep,restore_deep,restore,WORK,HERE,sha,
                           sha256,torch,DEV,OUT,WIDTH,nn,perf_counter,json,argparse)
from actor_train import export
from reinforce import compact_validation
from policy_update import measure
import torch.nn.functional as F
import subprocess,math,sys,copy,gc


def train(a):
    assert sys.platform=='win32' and __debug__ and torch.cuda.is_available()
    assert a.name.isalnum() and a.width==128 and 0<a.blocks<=a.epochs and a.epochs%a.blocks==0
    assert a.begin>=0 and a.span>0 and a.begin+a.span*a.blocks<=120
    dest=WORK/a.name;dest.mkdir()
    torch.manual_seed(a.seed);torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=True
    start=perf_counter()
    pool=Atlas(a.src,a.begin,a.begin+a.span)
    sim=Simulation(a.batch);cam=Preview()
    valid,held,streams=compact_validation(pool,a)
    model=Deep(a.width,a.dropout).to(DEV)
    model.normalize(pool,cam)
    if a.resume:
        previous,meta=restore_deep(a.parent)
        assert meta['camera']==cam.key
        model.load_state_dict(previous.state_dict())
    else:
        previous,meta=restore(a.parent)
        model.inherit(previous)
    del previous
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.03,fused=True)
    cfg=dict(args=vars(a),head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
             code=sha(HERE/'academy.py'),camera=cam.key,sim=sha256(sim.source).hexdigest(),
             projection=sha(HERE/'prospect_cuda.py'),policy=sha(HERE/'actor_train.py'),
             game=sha(HERE/'gpu_judge.py'),validation=sha(HERE/'reinforce.py'),
             data=[pool.digest],width_input=WIDTH,parent=meta['weights'],
             device=torch.cuda.get_device_name(),torch=str(torch.__version__))
    def check():
        model.eval()
        return measure(model,valid,held,streams,sim,a)
    initial=check()
    print('initial',initial,flush=True)
    def step(ids,update):
        scene,x,codes,error=cam.query(pool,ids)
        legal=codes!=OUT
        t=pool.targets(ids)
        best=t[:,7]
        correct=legal&(codes==best[:,None])
        bad=(correct.sum(1)!=1)|(error!=0)
        index=pool.frames[ids,0]-pool.start
        future=pool.decks[index,3].float()
        win=(future==0).float()
        left=pool.decks[index,2]-pool.frames[ids,1]
        value=torch.stack([win,torch.exp(-future/42.),torch.exp(-future/110.)]+[
                   torch.maximum(win,(left>=k).float())for k in [12,32,64]],dim=1)
        item=(best<0)|(best>=1000)
        scarce=(t[:,0]>=4)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            logits,y=model(scene,x,legal)
        v=F.binary_cross_entropy_with_logits(y,value,reduction='none').mean(1)
        lp=logits.log_softmax(1)
        ce=-(lp*correct).sum(1)
        if update:
            candidate=(codes[:,:,None]==t[:,None,21:25])&legal[:,:,None]
            p=(candidate*t[:,None,25:29]).sum(2).float()
            mass=p.sum(1).clamp(min=1)
            soft=(~item)*(best==t[:,8])*(mass>1)*a.soft
            cost=(1.-soft)*ce-soft*((p/mass[:,None])*lp).sum(1)
            weight=1.+a.item*item+a.scarce*scarce
            return (weight*cost+a.value*v).mean(),bad.sum()
        pick=codes.gather(1,logits.argmax(1,keepdim=True))[:,0]
        good=pick==best
        used=(pick<0)|(pick>=1000)
        return torch.stack([bad,ce,v,good,item,used,item&good,scarce,scarce&good,
                            (win-y[:,0].sigmoid()).square()],dim=1)

    history=[];total=0
    best=initial['score']-.01*a.prior
    chosen=copy.deepcopy(model);cfg.update(initial=initial,selected=0)
    for epoch in range(a.epochs):
        if epoch and epoch%(a.epochs//a.blocks)==0:
            del pool
            gc.collect();torch.cuda.empty_cache()
            part=a.begin+(epoch*a.blocks//a.epochs)*a.span
            pool=Atlas(a.src,part,part+a.span)
            cfg['data'].append(pool.digest)
        model.train()
        errors=[];losses=[]
        train=pool.fit[torch.randperm(len(pool.fit),device=DEV)]
        for j,ids in enumerate(train.split(a.batch)):
            progress=(epoch+j*a.batch/len(train))/a.epochs
            opt.param_groups[0]['lr']=a.lr*min(.12+progress*24,1.)*(.08+.92*math.cos(math.pi*progress/2)**2)
            opt.zero_grad(set_to_none=True)
            loss,bad=step(ids,True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.5)
            opt.step()
            errors.append(bad);losses.append(loss.detach())
            if j==127 and epoch==0:
                print('first batches',float(torch.stack(losses).mean()),int(torch.stack(errors).sum()),
                      round(perf_counter()-start,2),flush=True)
        assert int(torch.stack(errors).sum())==0
        model.eval()
        with torch.no_grad():
            val=torch.cat([step(ids,False)for ids in pool.valid.split(a.batch)])
            err,nll,value,acc,items,pred,agree,hard,hit,brier=val.mean(0).tolist()
            assert err==0 and math.isfinite(nll) and math.isfinite(value)
            result=check()
            metric=result['score']-.01*nll
            total+=len(train)
            record=dict(epoch=epoch+1,seen=total,loss=float(torch.stack(losses).mean()),nll=nll,
                        accuracy=acc,recall=agree/items,precision=agree/max(pred,1e-9),scarce=hit/hard,
                        value=value,brier=brier,valid=result,seconds=perf_counter()-start)
            if metric>best:
                best=metric;chosen=copy.deepcopy(model);cfg['selected']=epoch+1
            history.append(record)
            print(epoch+1,'seen',total,'nll',round(nll,5),'imitate',round(acc,5),'tight',round(hit/hard,5),
                  'item',round(agree/items,5),'valid',result,'best',cfg['selected'],round(record['seconds'],2),flush=True)
    torch.save(chosen.state_dict(),dest/'actor.pt')
    export(chosen,dest/'net.bin')
    torch.save(model.state_dict(),dest/'final.pt')
    cfg.update(weights=sha(dest/'actor.pt'),export=sha(dest/'net.bin'),last=sha(dest/'final.pt'),
               history=history,steps=total,seconds=perf_counter()-start,peak_mib=round(torch.cuda.max_memory_allocated()/2**20))
    (dest/'fit.json').write_text(json.dumps(cfg,sort_keys=True,indent=2,allow_nan=False)+'\n',newline='\n')
    print('selected',cfg['selected'],cfg['weights'],cfg['peak_mib'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--parent',default='swiftLong')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--src',default='walks')
    p.add_argument('--begin',type=int,default=0)
    p.add_argument('--span',type=int,default=16)
    p.add_argument('--blocks',type=int,default=2)
    p.add_argument('--batch',type=int,default=4096)
    p.add_argument('--width',type=int,default=128)
    p.add_argument('--dropout',type=float,default=.035)
    p.add_argument('--lr',type=float,default=.0015)
    p.add_argument('--epochs',type=int,default=10)
    p.add_argument('--seed',type=int,default=241827)
    p.add_argument('--scarce',type=float,default=.40)
    p.add_argument('--item',type=float,default=1.15)
    p.add_argument('--soft',type=float,default=.14)
    p.add_argument('--value',type=float,default=.28)
    p.add_argument('--prior',type=float,default=.95)
    p.add_argument('--check',type=int,default=1600)
    p.add_argument('--grant',type=int,default=0,choices=(0,))
    p.add_argument('--worlds',type=int,default=3)
    train(p.parse_args())
