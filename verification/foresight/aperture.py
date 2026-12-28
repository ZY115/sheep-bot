"""Alternate recognition conditions inside the CUDA training judge.

Only the openings of the growth corpus are admitted. Colored hidden faces and
geometry stay in that judge. No official confirmation rows enter this code.
"""
from prospect_cuda import (Simulation,Preview,Deep,Kernel,ct,C,A,WIDTH,OUT,nn,torch,
                           sha256,sha,json,WORK,HERE,DEV,enhanced,restore_deep,restore)
from gpu_judge import Arena,source,PUBLIC,IDLE
from course import group,PER
from growth import DEST,SHARDS
from types import SimpleNamespace
from time import perf_counter
from collections import Counter
import argparse,csv,numpy as np,sys,subprocess


def program(wide,mode='default',forget=False):
    assert mode in ('default','strict','limited','binary','bright','nopile')
    original=enhanced(True) if wide else source([*PUBLIC,'course_step.cu','course_play.cu'])
    def swap(x,y,count=1):
        nonlocal original
        assert original.count(x)==count,x
        original=original.replace(x,y)
    if mode in ('strict','limited'):
        swap(b'__popcll(cover)>38',b'__popcll(cover)>20',2)
        swap(b'__popcll(cover)<=38',b'__popcll(cover)<=20')
    elif mode=='bright':
        swap(b'__popcll(cover)<=38',b'cover==0')
        swap(b'if(m.toggle>=0||act==Wash)uncover',b'if(i<Words)f.known[i]=f.lit[i];__syncthreads(); if(m.toggle>=0||act==Wash)uncover')
        # On an undo lit[] can lose a previously bright neighbor.
        swap(b'if(i<d.total&&has(f.known,i))\n        atomicOr(&m.names',b'if(i<Words)f.known[i]=f.lit[i];__syncthreads(); if(i<d.total&&has(f.known,i))\n        atomicOr(&m.names')
    if mode in ('binary','limited','nopile'):
        swap(b'lit?pile(c):0',b'0' if mode=='nopile' else b'int(lit&&pile(c)>0)')
    if forget:
        swap(b'f.held=-1;f.stock&=~4;f.mixed=1;',b'f.held=f.last=-1;f.stock&=~4;f.mixed=1;')
    return original+b'\n'+(HERE/'initial.cu').read_bytes()


class Field(Arena):
    def __init__(self,batch,wide,mode='default',forget=False):
        assert 0<batch<=16384
        self.capacity=batch
        self.width=WIDTH if wide else 128
        self.mode=mode
        def buf(*sizes,dtype=torch.int32):
            return torch.zeros(sizes,device=DEV,dtype=dtype)
        self.states=buf(batch,544);self.scores=buf(batch,16)
        self.err=buf(batch)
        self.ctx=buf(batch,C,dtype=torch.int8)
        self.feat=buf(batch,A,self.width,dtype=torch.int8)
        self.map=buf(batch,A)
        self.ix=torch.arange(batch,device=DEV,dtype=torch.int32)
        self.source=program(wide,mode,forget)
        self.module=Kernel(self.source,b'start')
        def entry(name):
            obj=Kernel.__new__(Kernel)
            obj.__dict__.update(self.module.__dict__)
            obj.kernel=ct.c_void_p()
            obj.check(obj.cu.cuModuleGetFunction(ct.byref(obj.kernel),obj.module,name))
            return obj
        self.cont=entry(b'turn')
        self.reset=entry(b'opening')

    def prepare(self,atlas,grant):
        assert grant in (0,1,3,5,6,7,15)
        assert (atlas.frames[:,1]==0).all()
        atlas.frames[:,35:36].view(torch.int16)[:,1]=grant
        self.reset.launch(len(atlas.frames),352,atlas.decks,atlas.frames)

    @torch.no_grad()
    def run(self,atlas,models,roots,streams,guard=0):
        ids=self.open(atlas,roots,streams,torch.zeros_like(roots))
        picks=torch.full_like(ids,IDLE)
        for i in range(385):
            c,x,m=self.step(ids,picks)
            if i==384:break
            if i%16==15:
                self.test(len(roots))
                active=self.scores[ids,0]==0
                ids=ids[active]
                if len(ids)==0:break
                c,x,m=c[active],x[active],m[active]
            legal=m!=OUT
            with torch.autocast('cuda',dtype=torch.bfloat16):
                z=sum(net(c,x[:,:,:len(net.am)],legal)[0] for net in models)
            if guard:
                # Candidate with six distinct faces; no M or R can bail it out.
                risky=x[:,:,107]>0
                if guard==1:risky=risky&((c[:,16]+c[:,19]==0)[:,None])
                other=legal&~risky
                z=z.masked_fill(risky&other.any(1,keepdim=True),-2.e7)
            picks=m.gather(1,z.argmax(1,keepdim=True))[:,0].contiguous()
        self.test(len(roots))
        result=self.scores[:len(roots)].clone()
        assert ((result[:,0]==1)|(result[:,0]==2)).all()
        assert ((result[:,0]==1)==(result[:,1]==0)).all()
        return result


def openings(src,first,end):
    assert sys.platform=='win32' and src.isalnum() and 0<=first<end<=SHARDS
    assert sha(DEST/f'index{SHARDS}.json')=='3c6b4c14591f7d9da80ad6e281df8b0135f55a6c6375fcbd82e87f62f990cab7'
    decks=[];frames=[];labels=[];out=[]
    for k in range(first,end):
        d,f=group(src,PER*k,PER*(k+1))
        spans=np.cumsum(d[:,2])-d[:,2]
        assert (f[spans,1]==0).all()
        decks.append(d);frames.append(f[spans])
        with (DEST/f'{k}.csv').open(encoding='utf-8-sig')as fp:
            for j,row in enumerate(csv.DictReader(fp)):
                assert int(row['case'])==j and int(d[j,0])==k*PER+j
                labels.append(row['group'])
        out.append((len(f),sha256(d.tobytes()+f[spans].tobytes()).hexdigest()))
    decks=np.concatenate(decks)
    firsts=np.concatenate(frames)
    # Evaluation loads no teacher suffixes and discards all targets.
    firsts[:,35:50].view('<i2')[:,7:9]=-999
    firsts[:,35:50].view('<i2')[:,21:30]=0
    decks[:,2:4]=0
    decks[:,356:]=0
    return SimpleNamespace(decks=torch.tensor(decks,device=DEV),frames=torch.tensor(firsts,device=DEV),
                           groups=np.array(labels),data=out,start=first*PER)


def model(name):
    assert name.isalnum()
    width=json.loads((WORK/name/'fit.json').read_text()).get('width_input',128)
    net,info=(restore_deep if width>128 else restore)(name)
    net.eval().requires_grad_(False)
    return net,info


def test(a):
    assert sys.platform=='win32' and __debug__ and torch.cuda.is_available() and a.name.isalnum()
    torch.set_num_threads(1)
    dst=WORK/a.name;dst.mkdir()
    pool=openings(a.src,a.begin,a.end)
    nets={};hashes={}
    for s in a.actors:
        for n in s.split('+'):
            if n not in nets:
                net,info=model(n);nets[n]=net;hashes[n]=info['weights']
    wide=any(len(n.am)>128 for n in nets.values())
    valid=torch.ones(len(pool.frames),device=DEV,dtype=torch.bool)
    if a.held:valid=pool.decks[:,0]%20==19
    root=torch.arange(len(valid),device=DEV,dtype=torch.int32)[valid].repeat_interleave(a.worlds)
    if a.count:root=root[:a.count*a.worlds].contiguous()
    deal=pool.decks[root,0].int()
    world=torch.arange(len(root),device=DEV,dtype=torch.int32)%a.worlds
    streams=(deal*6524819+world*57271+743249).int()
    m=dict(args=vars(a),data=pool.data,models=hashes,program={},outputs={},device=torch.cuda.get_device_name(),
           cpu=sha(HERE/'aperture.py'),torch=str(torch.__version__),
           head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    def save(key,res):
        dest=dst/(key+'.npy')
        tensor=torch.cat([deal[:,None],world[:,None],res],1)
        with dest.open('xb')as f:np.save(f,tensor.cpu().numpy(),allow_pickle=False)
        m['outputs'][key]=sha(dest)
        with (dst/'meta.json').open('w',newline='\n')as f:json.dump(m,f,indent=2,sort_keys=True)
    for obs in a.modes:
        sim=Field(a.batch,wide,obs,a.forget)
        m['program'][obs]=sha256(sim.source).hexdigest()
        for grant in a.inventory:
            sim.prepare(pool,grant)
            for label in a.actors:
                family=[nets[n]for n in label.split('+')]
                for safety in a.guard:
                    k=f'{obs}-{grant}-{label}-{safety}'
                    t=perf_counter();raw=[]
                    for j in range(0,len(root),a.batch):
                        sl=slice(j,j+a.batch)
                        raw.append(sim.run(pool,family,root[sl],streams[sl],safety))
                    r=torch.cat(raw)
                    save(k,r)
                    print(k,int((r[:,1]==0).sum()),len(r),'remaining',round(float(r[:,1].float().mean()),2),
                          'irreversible',int(r[:,7].sum()),'steps',int(r[:,2].sum()),round(perf_counter()-t,1),flush=True)
        del sim


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('actors',nargs='+')
    p.add_argument('--src',default='walks')
    p.add_argument('--begin',type=int,default=64)
    p.add_argument('--end',type=int,default=80)
    p.add_argument('--batch',type=int,default=8192)
    p.add_argument('--held',action='store_true')
    p.add_argument('--forget',action='store_true')
    p.add_argument('--count',type=int)
    p.add_argument('--worlds',type=int,default=1)
    p.add_argument('--inventory',type=int,nargs='+',default=[7,15])
    p.add_argument('--guard',type=int,nargs='+',choices=(0,1,2),default=[0])
    p.add_argument('--modes',nargs='+',default=['default'])
    test(p.parse_args())
