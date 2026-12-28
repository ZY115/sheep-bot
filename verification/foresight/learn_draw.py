"""Blind pile posterior. Deal-level split, permutation-equivariant over seen types."""
from foundation import WORK,sys,json,Path,sha,sha256,subprocess
from growth import PER,SHARDS
from time import perf_counter
import numpy as np
import torch
from torch import nn
import copy,math,argparse

DEV='cuda'
COLORS,D=20,64
LAYOUT=[64,96,48,144,96,48,1]


def dataset(a):
    assert a.source.isalnum() and 0<a.count<=SHARDS
    src=WORK/a.source
    settings=json.loads((src/'settings.json').read_text())
    assert settings['binary']['target']=='draws'
    files=[src/(str(i)+'.bin')for i in range(0,a.count*PER,16)]
    total=sum(p.stat().st_size for p in files)//1296
    assert total>0
    free,_=torch.cuda.mem_get_info()
    dev=DEV if total*1296<free-3_000_000_000 else 'cpu'
    x=torch.empty((total,COLORS,D),device=dev,dtype=torch.int8)
    header=np.empty((total,8),dtype='<i2')
    digest=sha256()
    m=0
    for i in range(0,len(files),64):
        buf=[]
        for p in files[i:i+64]:
            binary=p.read_bytes()
            digest.update(sha256(binary).digest())
            arr=np.frombuffer(binary,'i1').reshape(-1,1296)
            ids=arr.view('<i4')[:,0]
            assert ids.min()>=int(p.stem) and ids.max()<int(p.stem)+16
            buf.append(arr)
        input=np.concatenate(buf)
        n=len(input)
        header[m:m+n]=input[:,:16].view('<i2')
        x[m:m+n].copy_(torch.from_numpy(input[:,16:].reshape(-1,COLORS,D)))
        m+=n
    assert m==total
    goal=header[:,5].astype('i')
    kinds=header[:,4]
    ids=header.view('<i4')[:,0]
    assert (ids[1:]>=ids[:-1]).all() and (kinds<=18).all()
    assert (goal>=0).all() and (goal<=kinds+1).all()
    train=ids%20!=19
    t=torch.tensor(np.flatnonzero(train),device=DEV)
    v=torch.tensor(np.flatnonzero(~train),device=DEV)
    labels=torch.tensor(goal,dtype=torch.long,device=DEV)
    stat=dict(rows=total,train=len(t),held=len(v),data=digest.hexdigest(),settings=settings,
              train_deals=len(np.unique(ids[train])),held_deals=len(np.unique(ids[~train])))
    def get(idx):
        if dev==DEV:r=x[idx]
        else:r=x[idx.cpu()].to(DEV)
        g=labels[idx]
        # Type names previously observed but wholly forgotten on shuffle have
        # no available evidence. Pool them with other unseen outcomes.
        valid=(r[:,:,26]>0)|(r[:,:,0]>0)|(r[:,:,1]>0)
        typ=r[:,0,6].long()
        g=torch.where(valid.gather(1,g[:,None])[:,0],g,typ)
        return r.float(),valid,g
    print('resident',dev,'observations',total,'held',len(v),flush=True)
    return get,t,v,stat


class Posterior(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.encode=nn.Sequential(nn.Linear(D,96),nn.SiLU(),nn.Dropout(d*.5),
                                  nn.Linear(96,48),nn.SiLU())
        self.merge=nn.Sequential(nn.Linear(144,96),nn.SiLU(),nn.Dropout(d),
                                 nn.Linear(96,48),nn.SiLU(),nn.Linear(48,1))

    def forward(self,z,ok):
        v=self.encode(z)
        m=ok[:,:,None]
        mean=(v.float()*m).sum(1,keepdim=True)/m.sum(1,keepdim=True)
        mx=v.masked_fill(~m,-10000.).amax(1,keepdim=True)
        mix=torch.cat((v,mean.to(v.dtype).expand_as(v),mx.expand_as(v)),2)
        return self.merge(mix)[:,:,0].float().masked_fill(~ok,-1e6)


def export(path,net,mean,scale):
    values=[mean,scale]
    for part in [net.encode,net.merge]:
        for layer in part:
            if isinstance(layer,nn.Linear):values.extend([layer.weight.T,layer.bias])
    with path.open('xb') as f:
        for v in values:f.write(v.detach().cpu().numpy().astype('<f4').tobytes())


def prior(raw,valid,limit):
    v=raw[:,:,26]
    low=raw[:,:,27]
    residual=torch.maximum(limit-v,low)
    # A floor for deviations from the nominal deck and a separate class for
    # a probe where no unique new bright tile appears.
    unknown=raw[:,:,0]>0
    count=raw[:,:,11]+(limit==15)*0
    p=torch.where(unknown,count*limit+.10,residual+.05)
    p=torch.where(raw[:,:,1]>0,0.,p)*valid
    p=p/p.sum(1,keepdim=True).clamp(min=.0001)
    return .992*p+.008*raw[:,:,1]


def evaluate(raw,valid,g,p):
    hit=(raw[:,:,16]==2)
    pair=(raw[:,:,16]==1)
    y=torch.nn.functional.one_hot(g,COLORS)
    def event(mask):
        x=(p*mask).sum(1)
        t=(y*mask).sum(1).float()
        return [x,t,(x-t).square()]
    common=[-p.gather(1,g[:,None])[:,0].clamp(min=1e-9).log(),(p.argmax(1)==g).float(),
            (p-y).square().sum(1),raw[:,0,4],raw[:,0,3],(g>raw[:,0,6]).float(),raw[:,0,7]]
    return torch.stack([*common,*event(hit),*event(pair),*event(hit|pair),*event(raw[:,:,37]>0)],1)


def statistics(arr):
    d={}
    for name,m in [('all',arr[:,3]>=0),('full',arr[:,3]==5),('pre',arr[:,4]==0),
                   ('mixed',arr[:,4]>0),('late',arr[:,6]>=60)]:
        if m.sum()<1:continue
        r=arr[m]
        keys='nll top1 brier slots mixed empty turn3 p_hit hit brier_hit p_pair pair brier_pair p_any any brier_any p_visible visible brier_visible'
        row=dict(zip(keys.split(),map(float,r.mean(0,dtype='f8'))))
        row['n']=len(r)
        row['calibration']=[]
        for b in range(10):
            u=r[(r[:,13]>=b/10)&(r[:,13]<(b+1)/10)]
            if len(u):
                row['calibration'].append([len(u),float(u[:,13].mean()),float(u[:,14].mean())])
        d[name]=row
    return d


def train(a):
    assert __debug__ and sys.platform=='win32' and torch.cuda.is_available() and a.name.isalnum()
    dest=WORK/a.name;dest.mkdir()
    start=perf_counter()
    torch.set_num_threads(1);torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32=True
    get,t,v,meta=dataset(a)
    net=Posterior(a.dropout).to(DEV)
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.035,fused=True)
    sample=t[torch.randperm(len(t),device=DEV)[:30000]]
    r,m,g=get(sample)
    std,mean=torch.std_mean(r[m],dim=0)
    scale=std.clamp(min=.12)
    assert torch.isfinite(mean).all()
    def normalize(raw):
        return ((raw-mean)/scale).clamp(-12.,12.)
    meta.update(layout=LAYOUT,activation='SiLU',code=sha(Path(__file__)),args=vars(a),
                head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                torch=str(torch.__version__),device=torch.cuda.get_device_name())
    best=float('inf');records=[]
    for epoch in range(a.epochs):
        net.train()
        opt.param_groups[0]['lr']=a.lr*min(.55+epoch*.45,1.)*(.1+.9*math.cos(math.pi*epoch/(2*a.epochs))**2)
        losses=[]
        for idx in t[torch.randperm(len(t),device=DEV)].split(a.batch):
            r,m,g=get(idx)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                pred=net(normalize(r),m)
            loss=nn.functional.cross_entropy(pred,g)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),3.)
            opt.step()
            losses.append(loss.detach())
        net.eval()
        with torch.no_grad():
            val=[]
            for idx in v.split(a.batch):
                r,m,g=get(idx)
                pred=net(normalize(r),m)
                val.append(nn.functional.cross_entropy(pred,g,reduction='none'))
            metric=float(torch.cat(val).mean())
            fit=float(torch.stack(losses).mean())
            assert math.isfinite(metric) and math.isfinite(fit)
            if metric<best:
                best=metric;chosen=copy.deepcopy(net);meta['selected']=epoch+1
            records.append(dict(epoch=epoch+1,held=metric,loss=fit))
            print(epoch+1,'nll',round(fit,6),round(metric,6),round(perf_counter()-start,1),flush=True)
    reports={}
    with torch.no_grad():
        for idx in v.split(a.batch):
            r,m,g=get(idx)
            p=chosen(normalize(r),m).softmax(1)
            lo,hi=prior(r,m,15),prior(r,m,18)
            plain=m.float()/m.sum(1,keepdim=True)
            for key,q in [('uniform',plain),('five',lo),('six',hi),('blend',.5*(lo+hi)),('model',p)]:
                reports.setdefault(key,[]).append(evaluate(r,m,g,q))
    stats={k:statistics(torch.cat(u).cpu().numpy())for k,u in reports.items()}
    for key,group in stats.items():
        print(key,[(k,*(round(r[t],6)for t in ('nll','top1','brier_any','brier_visible')))
                      for k,r in group.items() if k in ('all','full','late')],flush=True)
    export(dest/'net.bin',chosen,mean,scale)
    meta.update(history=records,validation=stats,weights=sha(dest/'net.bin'))
    (dest/'fit.json').write_text(json.dumps(meta,sort_keys=True,indent=2)+'\n',newline='\n')
    print('selected',meta['selected'],meta['weights'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--source',default='faces')
    p.add_argument('--count',type=int,default=12)
    p.add_argument('--batch',type=int,default=4096)
    p.add_argument('--dropout',type=float,default=.06)
    p.add_argument('--lr',type=float,default=.003)
    p.add_argument('--epochs',type=int,default=12)
    p.add_argument('--seed',type=int,default=728211)
    train(p.parse_args())
