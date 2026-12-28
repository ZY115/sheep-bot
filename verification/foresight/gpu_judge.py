"""Batched closed-loop games or shared-world counterfactuals, training only."""
from course_cuda import *
from actor_train import restore
from torch import nn
import ctypes as ct

IDLE=-5000
STRIDE=544
OUTCOMES=16


class Arena:
    def __init__(self,batch):
        assert batch<=32768
        self.capacity=batch
        def buf(*sizes,dtype=torch.int32):
            return torch.zeros(sizes,device=DEV,dtype=dtype)
        self.states=buf(batch,STRIDE);self.scores=buf(batch,OUTCOMES)
        self.err=buf(batch)
        self.ctx=buf(batch,C,dtype=torch.int8)
        self.feat=buf(batch,A,D,dtype=torch.int8)
        self.map=buf(batch,A)
        self.ix=torch.arange(batch,device=DEV,dtype=torch.int32)
        self.source=source([*PUBLIC,'course_step.cu','course_play.cu'])
        self.module=Kernel(self.source,b'start')
        self.cont=Kernel.__new__(Kernel)
        self.cont.__dict__.update(self.module.__dict__)
        self.cont.kernel=ct.c_void_p()
        self.cont.check(self.cont.cu.cuModuleGetFunction(ct.byref(self.cont.kernel),self.cont.module,b'turn'))

    def open(self,atlas,roots,seeds,regimes):
        n=len(roots)
        assert n<=self.capacity and all(t.dtype==torch.int32 and t.is_contiguous() and len(t)==n for t in [roots,seeds,regimes])
        self.err[:n].zero_()
        self.scores[:n].zero_()
        self.module.launch(n,THREADS,atlas.decks,atlas.frames,roots,seeds,regimes,self.states)
        return self.ix[:n]

    def step(self,idx,picks):
        n=len(idx)
        assert picks.dtype==idx.dtype==torch.int32 and picks.is_contiguous() and idx.is_contiguous()
        self.cont.launch(n,THREADS,self.states,picks,idx,self.ctx,self.feat,self.map,self.scores,self.err)
        return self.ctx[:n],self.feat[:n],self.map[:n]

    def test(self,n):
        check=int(torch.count_nonzero(self.err[:n]))
        if check:
            ix=self.err[:n].nonzero()[:,0]
            raise RuntimeError(('physical errors',check,self.err[ix][:12].tolist(),self.scores[ix][:5].tolist()))

    @torch.no_grad()
    def play(self,atlas,net,roots,seeds,regimes,first=None,chunk=24,cap=384):
        ids=self.open(atlas,roots,seeds,regimes)
        picks=torch.full_like(ids,IDLE) if first is None else first
        for i in range(cap+1):
            c,x,a=self.step(ids,picks)
            if i==cap:break
            if i%chunk==chunk-1:
                self.test(len(roots))
                rows=self.scores[ids,0]==0
                ids=ids[rows]
                if len(ids)==0:break
                c,x,a=c[rows],x[rows],a[rows]
            with torch.autocast('cuda',dtype=torch.bfloat16):
                logits,_=net(c,x,a!=OUT)
            picks=a.gather(1,logits.argmax(1,keepdim=True))[:,0].contiguous()
        self.test(len(roots))
        return self.scores[:len(roots)].clone()


def check(atlas,camera,sim):
    torch.manual_seed(734160)
    n=min(2048,sim.capacity//4,len(atlas.valid))
    root=atlas.valid[torch.randperm(len(atlas.valid),device=DEV)[:n]]
    roots=root.repeat(4)
    regimes=torch.arange(4,device=DEV,dtype=torch.int32).repeat_interleave(n)
    ids=sim.open(atlas,roots,roots+89307,regimes)
    z,x,m=sim.step(ids,torch.full_like(ids,IDLE))
    sim.test(len(ids))
    c,f,acts,err=camera.query(atlas,root)
    assert not err.any()
    for a,b in [(z,c),(x,f),(m,acts)]:
        assert torch.equal(a,b.repeat((4,)+(1,)*(b.ndim-1)))
    print('public matches all four initializations',n,'states',flush=True)
    # Replay a prefix before the first wash. Root labels are for audit only.
    ids0=atlas.opening[:min(256,sim.capacity)]
    ids=sim.open(atlas,ids0,ids0+13,torch.zeros_like(ids0))
    picks=torch.full_like(ids,IDLE)
    tested=0
    for j in range(97):
        z,x,m=sim.step(ids,picks)
        sim.test(len(ids0))
        teacher=ids0[ids]+j
        c,f,a,err=camera.query(atlas,teacher)
        assert (z==c).all() and (x==f).all() and (m==a).all() and not err.any(),j
        tested+=len(ids)
        picks=atlas.targets(teacher)[:,7].int()
        keep=(picks!=-103)&(j+1<atlas.decks[ids,2])
        ids=ids[keep];picks=picks[keep]
        if not len(ids):break
    print('public prefix transitions',tested,flush=True)


def validate(a):
    assert sys.platform=='win32' and __debug__ and torch.cuda.is_available()
    torch.set_num_threads(1)
    atlas=Atlas(a.src,a.begin,a.count)
    sim=Arena(a.batch);camera=Camera()
    print('judge',sha256(sim.source).hexdigest(),flush=True)
    if not a.no_check:check(atlas,camera,sim)
    roots=atlas.opening[(atlas.decks[:,0]%20)==19].repeat_interleave(a.worlds)
    streams=torch.arange(len(roots),device=DEV,dtype=torch.int32)*719203+39781
    regimes=torch.zeros_like(roots)
    for name in a.names:
        net,meta=restore(name)
        net.requires_grad_(False).eval()
        assert meta['camera']==camera.key
        start=perf_counter();results=[]
        for i in range(0,len(roots),a.batch):
            sl=slice(i,i+a.batch)
            results.append(sim.play(atlas,net,roots[sl],streams[sl],regimes[sl]))
        res=torch.cat(results)
        assert ((res[:,0]==1)|(res[:,0]==2)).all() and ((res[:,0]==1)==(res[:,1]==0)).all()
        assert (res[:,1]%3==0).all()
        ix=atlas.frames[roots,0]-atlas.start
        for grant in (7,15):
            ok=res[:,5]==grant
            print(name,grant,'games',int(ok.sum()),'teacher',int((atlas.decks[ix[ok],3]==0).sum()),
                  'student',int((res[ok,1]==0).sum()),'mean left',round(float(res[ok,1].float().mean()),3),
                  'irreversible',int(res[ok,7].sum()),'items',(res[ok,8:12]>0).sum(0).tolist(),flush=True)
        print(name,'steps',int(res[:,2].sum()),'seconds',round(perf_counter()-start,2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('names',nargs='+')
    p.add_argument('--src',default='walks')
    p.add_argument('--begin',type=int,default=0)
    p.add_argument('--count',type=int,default=8)
    p.add_argument('--batch',type=int,default=8192)
    p.add_argument('--worlds',type=int,default=1)
    p.add_argument('--no-check',action='store_true')
    validate(p.parse_args())
