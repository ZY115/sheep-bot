"""Compare known next groups with groups conditional on an inferred reveal."""
from gpu_judge import (Arena,Atlas,Camera,check,ct,C,D,A,OUT,DEV,Kernel,torch,WORK,HERE,sha,sha256,
                       argparse,json,nn,perf_counter,source)
from actor_train import Policy,restore
from course_cuda import twin
import numpy as np

WIDTH=256


def enhanced(full):
    code=source(['course_data.hpp','observation.hpp','prospect.hpp','course_view.cu'])
    if full:code+=b'\n'+source(['course_step.cu','course_play.cu'])
    assert code.count(b'q.describe(a,features+')==1
    code=code.replace(b'actor::F',b'prospect::Width')
    return code.replace(b'q.describe(a,features+',b'prospect::describe(q,a,features+')


class Preview(Camera):
    def __init__(self):
        self.init=torch.empty(1,device=DEV)
        self.src=enhanced(False)
        self.key=sha256(self.src).hexdigest()
        self.kernel=Kernel(self.src,b'encode')

    def raw(self,decks,frames,ids):
        assert ids.dtype==torch.int32 and ids.is_contiguous()
        n=len(ids)
        ctx=torch.empty((n,C),device=DEV,dtype=torch.int8)
        x=torch.empty((n,A,WIDTH),device=DEV,dtype=torch.int8)
        actions=torch.empty((n,A),device=DEV,dtype=torch.int32)
        error=torch.zeros(n,device=DEV,dtype=torch.int32)
        self.kernel.launch(n,352,decks,frames,ids,ctx,x,actions,error)
        return ctx,x,actions,error


class Simulation(Arena):
    def __init__(self,batch):
        assert 0<batch<=16384
        self.capacity=batch
        def buf(*sizes,dtype=torch.int32):
            return torch.zeros(sizes,device=DEV,dtype=dtype)
        self.states=buf(batch,544);self.scores=buf(batch,16)
        self.err=buf(batch)
        self.ctx=buf(batch,C,dtype=torch.int8)
        self.feat=buf(batch,A,WIDTH,dtype=torch.int8)
        self.map=buf(batch,A)
        self.ix=torch.arange(batch,device=DEV,dtype=torch.int32)
        self.source=enhanced(True)
        self.module=Kernel(self.source,b'start')
        self.cont=Kernel.__new__(Kernel)
        self.cont.__dict__.update(self.module.__dict__)
        self.cont.kernel=ct.c_void_p()
        self.cont.check(self.cont.cu.cuModuleGetFunction(ct.byref(self.cont.kernel),self.cont.module,b'turn'))


class Deep(Policy):
    def __init__(self,width=128,drop=.04):
        super().__init__(width,drop)
        self.local=nn.Linear(WIDTH,width)
        self.am=torch.zeros(WIDTH)
        self.asscale=torch.ones(WIDTH)

    @torch.no_grad()
    def inherit(self,base):
        params=base.state_dict()
        for name,value in self.state_dict().items():
            if name=='local.weight':
                value.zero_();value[:,:D].copy_(params[name])
            elif name in ('asscale','am'):value[:D].copy_(params[name])
            else:value.copy_(params[name])


def restore_deep(name,device=DEV):
    assert name.isalnum()
    loc=WORK/name
    info=json.loads((loc/'fit.json').read_text())
    assert sha(loc/'actor.pt')==info['weights'] and info['width_input']==WIDTH
    net=Deep(info['args']['width'],info['args']['dropout']).to(device)
    net.load_state_dict(torch.load(loc/'actor.pt',weights_only=True,map_location=device))
    return net,info


def audit(a):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    atlas=Atlas('walks',0,1)
    torch.manual_seed(648922)
    standard=Camera()
    extra=Preview()
    twin(extra,atlas)
    game=Simulation(a.batch)
    check(atlas,extra,game)
    init,parent=restore(a.actor)
    init.eval()
    net=Deep().to(DEV).eval()
    net.normalize(atlas,extra)
    net.inherit(init)
    orig=added=0
    with torch.no_grad():
        for trial in range(3):
            ids=atlas.fit[torch.randint(len(atlas.fit),(1024,),device=DEV)]
            c,x,m,err=standard.query(atlas,ids)
            h,y,m2,err2=extra.query(atlas,ids)
            assert not err.any() and not err2.any()
            assert torch.equal(c,h) and torch.equal(m,m2) and torch.equal(x,y[:,:,:D])
            z,w=init(c,x,m!=OUT)
            u,v=net(h,y,m2!=OUT)
            gap=max(float((z-u).abs().max()),float((w-v).abs().max()))
            assert gap<.0003,gap
            print('warm start',trial,gap,flush=True)
        ids=atlas.opening
        same=torch.zeros_like(ids)
        a1=Arena(a.batch)
        h=a1.play(atlas,init,ids,ids+719,same)
        t=perf_counter();r=game.play(atlas,net,ids,ids+719,same)
        print('time',perf_counter()-t,'games',len(ids),'differences',int((r!=h).any(1).sum()),flush=True)
        assert torch.equal(h,r)
        print('verified',int(h[:,2].sum()),'moves',extra.key,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--actor',default='climb1')
    p.add_argument('--batch',type=int,default=4096)
    audit(p.parse_args())
