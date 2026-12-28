"""Do interactions between public images help predict useful unknown draws?

Deliberately isolated from the gameplay process. This is a CUDA teacher,
evaluated on intact held-out training deals and suitable for later distillation.
"""
from learn_draw import (dataset,DEV,D,nn,torch,copy,math,json,Path,WORK,sha,sys,subprocess,
                        perf_counter,argparse,evaluate,statistics)


class Block(nn.Module):
    def __init__(self,width,heads,drop):
        super().__init__()
        self.heads=heads
        self.width=width
        self.qkv=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,3*width,bias=False))
        self.read=nn.Sequential(nn.Linear(width,width),nn.Dropout(drop))
        self.ff=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,2*width),nn.SiLU(),nn.Linear(2*width,width),nn.Dropout(drop))

    def forward(self,h,valid):
        n,c,d=h.shape
        q,k,v=self.qkv(h).view(n,c,3,self.heads,d//self.heads).permute(2,0,3,1,4).unbind()
        y=nn.functional.scaled_dot_product_attention(q,k,v,attn_mask=valid[:,None,None,:])
        h=h+self.read(y.transpose(1,2).reshape(n,c,d))
        return h+self.ff(h)


class Teacher(nn.Module):
    def __init__(self,a):
        super().__init__()
        self.start=nn.Sequential(nn.Linear(D,a.width),nn.SiLU(),nn.Linear(a.width,a.width))
        self.stack=nn.ModuleList([Block(a.width,a.heads,a.dropout)for i in range(a.layers)])
        self.out=nn.Sequential(nn.LayerNorm(a.width),nn.Linear(a.width,1))

    def forward(self,x,m):
        h=self.start(x)
        for layer in self.stack:h=layer(h,m)
        return self.out(h)[:,:,0].float().masked_fill(~m,-1.e6)


def train(a):
    assert __debug__ and sys.platform=='win32' and torch.cuda.is_available() and a.name.isalnum()
    dest=WORK/a.name;dest.mkdir()
    torch.set_num_threads(1);torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32=True
    get,t,v,meta=dataset(a)
    net=Teacher(a).to(DEV)
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.03,fused=True)
    sample=t[torch.randperm(len(t),device=DEV)[:30000]]
    r,m,g=get(sample)
    std,mean=torch.std_mean(r[m],dim=0);scale=std.clamp(min=.12)
    def encode(raw):
        return ((raw-mean)/scale).clamp(-10.,10.)
    meta.update(code=sha(Path(__file__)),inputs=sha(Path(__file__).with_name('learn_draw.py')),
                args=vars(a),torch=str(torch.__version__),device=torch.cuda.get_device_name(),
                head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                parameters=sum(p.numel()for p in net.parameters()))
    moment=perf_counter()
    best=float('inf');history=[]
    for epoch in range(a.epochs):
        net.train()
        losses=[]
        for j,idx in enumerate(t[torch.randperm(len(t),device=DEV)].split(a.batch)):
            progress=(epoch+j*a.batch/len(t))/a.epochs
            opt.param_groups[0]['lr']=a.lr*min(.12+progress*18,1.)*(.06+.94*math.cos(math.pi*progress/2)**2)
            x,m,y=get(idx)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                logits=net(encode(x),m)
            loss=nn.functional.cross_entropy(logits,y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            losses.append(loss.detach())
        net.eval()
        with torch.no_grad():
            val=[]
            for idx in v.split(a.batch):
                x,m,y=get(idx)
                logits=net(encode(x),m)
                val.append(evaluate(x,m,y,logits.softmax(1)))
            stats=statistics(torch.cat(val).cpu().numpy())
            metric=stats['all']['nll']
            fit=float(torch.stack(losses).mean().item())
            assert math.isfinite(metric) and math.isfinite(fit)
            row=dict(epoch=epoch+1,held=metric,top1=stats['all']['top1'],any=stats['all']['brier_any'],
                     late=stats['late']['top1'],train=fit,seconds=perf_counter()-moment)
            if metric<best:
                best=metric;chosen=copy.deepcopy(net);meta.update(selected=epoch+1,validation=stats)
            history.append(row)
            print(epoch+1,*[round(row[k],6)for k in ('train','held','top1','any','late','seconds')],flush=True)
    meta.update(history=history,peak_cuda_mib=round(torch.cuda.max_memory_allocated()/2**20))
    torch.save({'net':chosen.state_dict(),'mean':mean,'scale':scale},dest/'teacher.pt')
    meta.update(weights=sha(dest/'teacher.pt'))
    (dest/'fit.json').write_text(json.dumps(meta,sort_keys=True,indent=2)+'\n',newline='\n')
    print('selected',meta['selected'],meta['weights'],meta['peak_cuda_mib'],'MiB',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--source',default='faces')
    p.add_argument('--count',type=int,default=12)
    p.add_argument('--batch',type=int,default=2048)
    p.add_argument('--width',type=int,default=128)
    p.add_argument('--heads',type=int,default=4)
    p.add_argument('--layers',type=int,default=3)
    p.add_argument('--dropout',type=float,default=.08)
    p.add_argument('--lr',type=float,default=.001)
    p.add_argument('--epochs',type=int,default=16)
    p.add_argument('--seed',type=int,default=203917)
    train(p.parse_args())
