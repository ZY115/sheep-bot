"""CUDA observation, private judge storage and teacher-action alignment tests."""
from foundation import HERE,ROOT,WORK,sys,json,sha,sha256,Path
sys.path.insert(0,str(HERE))
sys.path.insert(1,str(ROOT/'verification/study/gpu'))
from course import group,PER
from cuda import Kernel
import torch
from time import perf_counter
import numpy as np
import argparse

A=64;D=128;C=64;OUT=-999;DEV='cuda';THREADS=352
PUBLIC=['course_data.hpp','observation.hpp','course_view.cu']


def source(names):
    return b'\n'.join((HERE/n).read_bytes()for n in names)


class Atlas:
    def __init__(self,src,begin,end):
        assert src.isalnum() and 0<=begin<end<=120
        path=WORK/src
        self.origin=json.loads((path/'settings.json').read_text())
        self.start=begin*PER;self.games=(end-begin)*PER
        self.src=src
        decks=[];frames=[];code=sha256()
        for i in range(begin,end):
            a,b=group(src,i*PER,(i+1)*PER)
            code.update(a.tobytes());code.update(b.tobytes())
            decks.append(a);frames.append(b)
        self.digest=code.hexdigest()
        d=np.concatenate(decks);f=np.concatenate(frames)
        del decks,frames
        assert len(d)==self.games and (d[:,0]==np.arange(self.start,self.start+self.games)).all()
        assert (f[:,0]==np.repeat(d[:,0],d[:,2])).all()
        self.opening=torch.tensor(np.cumsum(d[:,2])-d[:,2],device=DEV,dtype=torch.int32)
        self.decks=torch.tensor(d,device=DEV)
        self.frames=torch.tensor(f,device=DEV)
        self.size=len(f)
        self.index=torch.arange(len(f),device=DEV,dtype=torch.int32)
        split=self.frames[:,0]%20==19
        self.fit=self.index[~split];self.valid=self.index[split]
        print('judge decks',len(d),'training frames',len(self.fit),'held',len(self.valid),self.digest,flush=True)

    def targets(self,ids):
        return self.frames[ids,35:50].contiguous().view(torch.int16).long()


class Camera:
    def __init__(self):
        self.init=torch.empty(1,device=DEV)
        self.src=source(PUBLIC)
        self.key=sha256(self.src).hexdigest()
        self.kernel=Kernel(self.src,b'encode')

    def raw(self,decks,frames,ids):
        assert ids.dtype==torch.int32 and ids.is_contiguous()
        n=len(ids)
        ctx=torch.empty((n,C),device=DEV,dtype=torch.int8)
        x=torch.empty((n,A,D),device=DEV,dtype=torch.int8)
        actions=torch.empty((n,A),device=DEV,dtype=torch.int32)
        error=torch.zeros(n,device=DEV,dtype=torch.int32)
        self.kernel.launch(n,THREADS,decks,frames,ids,ctx,x,actions,error)
        return ctx,x,actions,error

    def query(self,atlas,ids):
        return self.raw(atlas.decks,atlas.frames,ids)


def twin(camera,atlas):
    # Pick one real teacher frame per deal. Permute colors only on cards that
    # have never been seen and never been taken; no other fields change.
    starts=atlas.opening
    length=atlas.decks[:,2]
    order=torch.arange(len(length),device=DEV,dtype=torch.int32)
    offset=(length.float()*((order%101).float()+1.)/103.).int()
    ids=starts+offset
    frame=atlas.frames[ids]
    deck=atlas.decks.clone()
    ids2=torch.arange(352,device=DEV)
    known=((frame[:,2:13]|frame[:,13:24])[:,ids2//32]>>(ids2%32))&1
    valid=(ids2[None,:]<deck[:,1:2])&(known==0)
    # Reverse just the masked subset. Keep the same hidden multiset.
    rank=valid.cumsum(1)
    count=valid.sum(1,keepdim=True)
    src=torch.where(valid,ids2[None,:],352).sort(1).values
    take=src.gather(1,(count-rank).clamp(0,351)).clamp(0,351)
    j=torch.where(valid,take,ids2[None,:])
    sub=deck[:,4:356]
    orig=sub.clone()
    sub.copy_((sub&((1<<26)-1))|(sub.gather(1,j)&(-1<<26)))
    after=deck[:,356:].view(torch.uint8)
    after.copy_(after.gather(1,j))
    # Teacher labels on the host-side storage may also change arbitrarily.
    retag=frame.clone()
    cols=retag[:,35:50].view(torch.int16)
    cols[:,7:9]=-1
    cols[:,21:30]=1234
    base=camera.query(atlas,ids)
    other=camera.raw(deck,retag,order)
    assert all(torch.equal(a,b)for a,b in zip(base,other))
    print('twins',len(ids),'changed hidden faces',int((sub!=orig).sum()),'identical actor inputs',flush=True)


def check(a):
    assert sys.platform=='win32' and __debug__ and torch.cuda.is_available()
    torch.set_num_threads(1)
    atlas=Atlas(a.src,0,a.count)
    camera=Camera()
    twin(camera,atlas)
    errors=[];jams=[];decisions=[];lengths=[];kicks=[]
    t=perf_counter()
    for ids in atlas.index.split(4096):
        z,x,m,e=camera.query(atlas,ids)
        target=atlas.targets(ids)
        ok=(m==target[:,7:8]).sum(1)
        failed=(e!=0)|(ok!=1)|(target[:,7]==OUT)
        if failed.any():
            j=int(failed.nonzero()[0])
            print('bad row',int(ids[j]),e[j],target[j,:9].tolist(),m[j,:20].tolist(),ok[j].item(),flush=True)
        assert not failed.any()
        assert (x[:,:,:5].sum(2)==(m!=OUT)).all()
        assert (z[:,0]==target[:,0]).all()
        assert (x[:,:,5]>=0).all() and (x[:,:,5]<=6).all()
        decisions.append(ok)
        lengths.append((m!=OUT).sum(1))
        jams.append((target[:,7]<0)|(target[:,7]>=1000))
        kicks.append(((m!=-999)&(m<0)).any(1)&((m>=0)&(m<1000)).any(1))
    length=torch.cat(lengths)
    print('total',len(torch.cat(decisions)),'items',int(torch.cat(jams).sum()),
          'joint',int(torch.cat(kicks).sum()),'max choices',int(length.max()),'mean',round(float(length.float().mean()),3),
          'elapsed',round(perf_counter()-t,3),'code',camera.key,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--count',type=int,default=1)
    p.add_argument('--src',default='walks')
    check(p.parse_args())
