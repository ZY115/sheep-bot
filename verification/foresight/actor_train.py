"""Distil the public Plan48 and inventory teacher into a CUDA rollout policy.

A separate prediction head learns how likely the observed state is to survive.
It never receives any teacher or judge fields as inputs. Only the loss sees labels.
"""
from course_cuda import (Atlas,Camera,DEV,WORK,sha,sha256,sys,HERE,Path,json,
                         A,C,D,OUT,torch,np,perf_counter,argparse)
from torch import nn
import torch.nn.functional as F
import math,copy,subprocess


class Policy(nn.Module):
    def __init__(self,width=128,drop=.04):
        super().__init__()
        self.local=nn.Linear(D,width)
        self.scene=nn.Sequential(nn.Linear(C,96),nn.SiLU(),nn.Linear(96,width))
        self.mid=nn.Sequential(nn.SiLU(),nn.Linear(width,64),nn.SiLU())
        self.merge=nn.Linear(64,96)
        self.pool=nn.Linear(128,96)
        self.end=nn.Sequential(nn.SiLU(),nn.Dropout(drop),nn.Linear(96,48),nn.SiLU(),nn.Linear(48,1))
        self.value=nn.Sequential(nn.Linear(128,96),nn.SiLU(),nn.Linear(96,48),nn.SiLU(),nn.Linear(48,6))
        self.register_buffer('cm',torch.zeros(C))
        self.register_buffer('cs',torch.ones(C))
        self.register_buffer('am',torch.zeros(D))
        self.register_buffer('asscale',torch.ones(D))

    def forward(self,c,x,legal):
        context=((c.float()-self.cm)*self.cs).clamp(-10.,10.)
        cards=((x.float()-self.am)*self.asscale).clamp(-10.,10.)
        y=self.mid(self.local(cards)+self.scene(context)[:,None,:])
        mean=(y*legal[:,:,None]).sum(1)/legal.sum(1,keepdim=True).clamp(min=1)
        mx=y.masked_fill(~legal[:,:,None],-10000.).amax(1)
        z=torch.cat([mean,mx],1)
        logits=self.end(self.merge(y)+self.pool(z)[:,None,:])[:,:,0].float()
        return logits.masked_fill(~legal,-1e6),self.value(z).float()

    @torch.no_grad()
    def normalize(self,atlas,camera):
        sample=atlas.fit[torch.randperm(len(atlas.fit),device=DEV)[:20000]]
        c=[];x=[]
        for ids in sample.split(2048):
            ctx,choices,map,err=camera.query(atlas,ids)
            assert not err.any()
            c.append(ctx);x.append(choices[map!=OUT])
        std,mean=torch.std_mean(torch.cat(c).float(),0)
        self.cm.copy_(mean);self.cs.copy_(1/std.clamp(min=.16))
        std,mean=torch.std_mean(torch.cat(x).float(),0)
        self.am.copy_(mean);self.asscale.copy_(1/std.clamp(min=.12))


def restore(name,device=DEV):
    assert name.isalnum()
    loc=WORK/name
    info=json.loads((loc/'fit.json').read_text())
    assert sha(loc/'actor.pt')==info['weights']
    net=Policy(info['args']['width'],info['args']['dropout']).to(device)
    net.load_state_dict(torch.load(loc/'actor.pt',weights_only=True,map_location=device))
    return net,info


def export(net,dest):
    tensors=[net.cm,net.cs,net.am,net.asscale]
    for layer in [net.local,net.scene[0],net.scene[2],net.mid[1],net.merge,net.pool,net.end[2],net.end[4],
                  net.value[0],net.value[2],net.value[4]]:
        tensors.extend([layer.weight.T,layer.bias])
    with dest.open('xb') as f:
        for a in tensors:f.write(a.detach().cpu().numpy().astype('<f4').tobytes())


def train(a):
    assert sys.platform=='win32' and __debug__ and torch.cuda.is_available()
    assert a.name.isalnum() and a.width%16==0
    dest=WORK/a.name;dest.mkdir()
    start=perf_counter()
    torch.set_num_threads(1);torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32=True
    atlas=Atlas(a.src,0,a.count);camera=Camera()
    model=Policy(a.width,a.dropout).to(DEV)
    if a.parent:
        net,src=restore(a.parent)
        assert src['camera']==camera.key
        model.load_state_dict(net.state_dict())
    else:model.normalize(atlas,camera)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.03,fused=True)
    info=dict(args=vars(a),code=sha(Path(__file__)),data=atlas.digest,camera=camera.key,
              reader=sha(HERE/'course_cuda.py'),origin=atlas.origin,
              frames=atlas.size,fit=len(atlas.fit),held=len(atlas.valid),device=torch.cuda.get_device_name(),
              torch=str(torch.__version__),parameters=sum(p.numel()for p in model.parameters()),
              head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    print('model',info['parameters'],'inputs',camera.key,flush=True)
    def step(ids,update):
        c,x,actions,err=camera.query(atlas,ids)
        head=atlas.targets(ids)
        act=head[:,7]
        legal=actions!=OUT
        right=(actions==act[:,None])&legal
        bad=(right.sum(1)!=1)|(err!=0)
        item=(act<0)|(act>=1000)
        tight=(head[:,0]>=4)
        b=atlas.frames[ids,0]-atlas.start
        ending=atlas.decks[b,3].float()
        waiting=(atlas.decks[b,2]-atlas.frames[ids,1]).float()
        win=(ending==0).float()
        survived=lambda t:torch.maximum(win,(waiting>=t).float())
        label=torch.stack((win,torch.exp(-ending/42),torch.exp(-ending/110),
                           survived(12),survived(32),survived(64)),1)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            logits,value=model(c,x,legal)
        logp=logits.log_softmax(1)
        nll=-(logp*right).sum(1)
        vl=F.binary_cross_entropy_with_logits(value,label,reduction='none').mean(1)
        if update:
            alt=(actions[:,:,None]==head[:,None,21:25])&legal[:,:,None]
            prob=(alt*head[:,None,25:29]).sum(2).float()
            mass=prob.sum(1).clamp(min=1)
            target=prob/mass[:,None]
            smooth=(~item)*(head[:,8]==act)*(mass>1)*a.soft
            ce=(1-smooth)*nll-smooth*(target*logp).sum(1)
            w=(1+a.item*item+.35*tight)
            loss=(ce*w+a.value*vl).mean()
            return loss,bad.sum()
        guess=actions.gather(1,logits.argmax(1)[:,None])[:,0]
        match=guess==act
        may=(guess<0)|(guess>=1000)
        late=(head[:,5]>=130)
        ambiguous=(legal.sum(1)>1)
        return torch.stack([nll,vl,bad.float(),match.float(),item.float(),(match&item).float(),may.float(),
                            (match&late).float(),late.float(),(match&ambiguous).float(),ambiguous.float(),
                            (match&tight).float(),tight.float(),(win-value[:,0].sigmoid()).square()],1)

    best=float('inf');history=[];now=perf_counter()
    for epoch in range(a.epochs):
        model.train();errors=[];losses=[]
        train_ids=atlas.fit[torch.randperm(len(atlas.fit),device=DEV)]
        for j,ids in enumerate(train_ids.split(a.batch)):
            progress=(epoch+j*a.batch/len(train_ids))/a.epochs
            opt.param_groups[0]['lr']=a.lr*min(.13+progress*25,1.)*(.08+.92*math.cos(math.pi*progress/2)**2)
            opt.zero_grad(set_to_none=True)
            loss,fail=step(ids,True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            opt.step()
            errors.append(fail);losses.append(loss.detach())
            if j==200 and epoch==0:
                print('first batches',round(float(torch.stack(losses).mean()),4),
                      int(torch.stack(errors).sum()),round(perf_counter()-now,1),flush=True)
        assert int(torch.stack(errors).sum())==0
        model.eval()
        with torch.no_grad():
            val=torch.cat([step(ids,False)for ids in atlas.valid.split(a.batch)])
            nll,vl,bad,acc,item,good,may,hitlate,late,hitopen,optional,tight,tightN,brier=val.mean(0).tolist()
            assert bad==0 and math.isfinite(nll) and math.isfinite(vl)
            metric=nll+.05*vl
            record=dict(epoch=epoch+1,loss=float(torch.stack(losses).mean()),nll=nll,value=vl,
                        accuracy=acc,item_recall=good/item,item_precision=good/max(may,1.e-9),late=hitlate/late,
                        open=hitopen/optional,tight=tight/tightN,brier=brier,seconds=perf_counter()-now)
            if metric<best:
                best=metric;chosen=copy.deepcopy(model);info['selected']=epoch+1
            history.append(record)
            print(epoch+1,*[round(record[t],5)for t in ['nll','accuracy','open','late','item_recall','item_precision','brier','seconds']],flush=True)
    torch.save(chosen.state_dict(),dest/'actor.pt')
    export(chosen,dest/'net.bin')
    info.update(weights=sha(dest/'actor.pt'),export=sha(dest/'net.bin'),history=history,
                seconds=perf_counter()-start,peak_mib=round(torch.cuda.max_memory_allocated()/2**20))
    (dest/'fit.json').write_text(json.dumps(info,sort_keys=True,indent=2)+'\n',newline='\n')
    print('selected',info['selected'],info['weights'],info['peak_mib'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--src',default='walks')
    p.add_argument('--count',type=int,default=8)
    p.add_argument('--epochs',type=int,default=7)
    p.add_argument('--batch',type=int,default=3072)
    p.add_argument('--width',type=int,default=128)
    p.add_argument('--dropout',type=float,default=.03)
    p.add_argument('--lr',type=float,default=.0026)
    p.add_argument('--item',type=float,default=2.)
    p.add_argument('--soft',type=float,default=.24)
    p.add_argument('--value',type=float,default=.10)
    p.add_argument('--seed',type=int,default=647720)
    p.add_argument('--parent')
    train(p.parse_args())
