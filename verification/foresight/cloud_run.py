"""CUDA conditional trajectories. Every GPU row has a Windows C++ reference."""
from foundation import HERE,ROOT,WORK,sha,json,sys,Path,subprocess,sha256
sys.path.insert(0,str(ROOT/'verification/study/gpu'))
from cuda import Kernel
from cloud_inputs import WIDTH
import torch
import numpy as np
import ctypes as c
import argparse
from time import perf_counter

CUDA=ROOT/'verification/study/gpu/cuda.py'


def source():
    return b'\n'.join((HERE/f).read_bytes()for f in ['cloud_board.hpp','cloud_path.hpp','cloud.cu'])


def read(p):
    body=p.read_bytes()
    h=np.frombuffer(body,'<i4',2)
    n,m=map(int,h)
    assert len(body)==8+2*WIDTH*n+4*7*m
    x=np.frombuffer(body,'<i2',n*WIDTH,8).reshape(n,WIDTH)
    a=np.frombuffer(body,'<i4',m*2,8+2*n*WIDTH).reshape(m,2)
    k=np.frombuffer(body,'<i4',m*5,8+2*n*WIDTH+8*m).reshape(m,5)
    assert (a[:,0]==k[:,2]).all() and (a[:,1]==k[:,4]).all() and (a[:,0]<n).all()
    return x,a,k


class Cpu:
    def __init__(self,label):
        path=WORK/(label+'.dll')
        assert sha(path)==json.loads(path.with_suffix('.json').read_text())['program']
        self.lib=c.CDLL(str(path))
        self.lib.integer_score.argtypes=[c.c_void_p,c.c_int,c.c_void_p,c.c_int,c.c_int,c.c_void_p]

    def calc(self,x,a,trials):
        assert x.flags.c_contiguous and x.dtype==np.int16 and a.flags.c_contiguous and a.dtype==np.int32
        z=np.empty((len(a),64),'<i4')
        rc=self.lib.integer_score(x.ctypes.data,len(x),a.ctypes.data,len(a),trials,z.ctypes.data)
        if rc:raise ValueError(('cpu',rc,a[rc-1]if rc>0 else None))
        return z


class Gpu:
    def __init__(self,source,trials,block):
        self.anchor=torch.empty(1,device='cuda')
        self.compiled=Kernel(source,b'compare')
        assert trials in (64,128,256,512) and 0<block<=65535
        self.trials=trials
        self.block=block

    def calc(self,x,a):
        inputs=torch.tensor(x,device='cuda')
        steps=torch.tensor(a,device='cuda')
        assert inputs.is_contiguous() and steps.is_contiguous()
        y=torch.empty((len(a),64),dtype=torch.int32,device='cuda')
        for j in range(0,len(a),self.block):
            rows=steps[j:j+self.block]
            self.compiled.launch(len(rows),self.trials,inputs,rows,y[j:])
        return y.cpu().numpy()


def validate(y,a,x,m):
    if y.min()<0:
        k=int(np.where(y[:,63]<0)[0][0])
        raise ValueError(('bad path',k,a[k],x[a[k,0],:10],y[k,63]))
    z=y.reshape(-1,2,32)
    assert (z[:,:,0]<=16*m).all() and (z[:,:,0]>=m).all()
    assert (z[:,:,1]<=5*m).all() and (z[:,:,2]<=6*m).all()
    assert (z[:,:,4]>=z[:,:,5]).all() and (z[:,:,5]>=z[:,:,6]).all()
    assert (z[:,:,8]<=z[:,:,9]).all() and (z[:,:,9]<=z[:,:,10]).all()
    assert (z[:,:,10]<=z[:,:,1]).all() and (z[:,:,11]<=z[:,:,1]).all()
    assert (z[:,:,12]<=4*m).all() and (z[:,:,16]<=z[:,:,17]).all()
    assert (z[:,:,20]<=z[:,:,7]).all() and (z[:,:,4]<=m).all() and (z[:,:,7]<=m).all()
    assert (z[:,:,24:28]<=m).all() and (z[:,:,28]<=6*m).all() and (z[:,:,29]<=z[:,:,0]).all()
    assert (z[:,:,30]<=z[:,:,29]).all()


def run(v):
    assert __debug__ and sys.platform=='win32' and torch.cuda.is_available()
    assert v.out.isalnum() and v.cpu.isalnum() and v.src.isalnum()
    assert v.first%16==v.end%16==0 and 0<=v.first<v.end<=19200
    assert 0<=v.audit<=1 and 1<=v.group<=64
    src=WORK/v.src;dest=WORK/v.out;dest.mkdir(exist_ok=True)
    code=source()
    ht=sha256(code).hexdigest()
    meta=dict(source=sha(src/'settings.json'),kernel=ht,trials=v.trials,depth=16,
              module=sha(Path(__file__)),reference=sha(WORK/(v.cpu+'.dll')),runner=sha(CUDA),
              device=torch.cuda.get_device_name(),cuda=torch.version.cuda,torch=str(torch.__version__))
    mark=dest/'settings.json'
    if mark.exists():assert json.loads(mark.read_text())==meta
    else:mark.write_text(json.dumps(meta,sort_keys=True,indent=2)+'\n',newline='\n')
    report=dest/f'batch{v.first}-{v.end}.json'
    files=[dest/f'{i}.bin' for i in range(v.first,v.end,16)]
    assert not report.exists() and not any(p.exists()for p in files)
    torch.set_num_threads(1)
    cpu=Cpu(v.cpu);gpu=Gpu(code,v.trials,v.block)
    print('CUDA',meta['device'],'trials',v.trials,'source',ht,flush=True)
    first=perf_counter();roots=arms=checked=turns=0;digest=sha256();input_digest=sha256()
    for start in range(v.first,v.end,16*v.group):
        parts=[];n=0
        for i in range(start,min(v.end,start+16*v.group),16):
            x,a,key=read(src/f'{i}.bin')
            for obj in (np.array([len(x),len(a)],'<i4'),x,a,key):input_digest.update(obj.tobytes())
            parts.append((x,a+np.array([n,0],'<i4'),key,i))
            n+=len(x)
        joined=np.concatenate([p[0]for p in parts])
        acts=np.concatenate([p[1]for p in parts])
        values=gpu.calc(joined,acts)
        validate(values,acts,joined,v.trials//2)
        roots+=n;arms+=len(acts);turns+=int(values[:,[0,32]].sum())
        if v.audit>0:
            step=1 if v.audit>=1 else int(1/v.audit)
            sample=np.ascontiguousarray(acts[::step])
            y=cpu.calc(joined,sample,v.trials)
            assert np.array_equal(values[::step],y),(start,abs(values[::step]-y).max())
            checked+=len(sample)
        pos=0
        for x,a,key,i in parts:
            block=values[pos:pos+len(a)];pos+=len(a)
            out=np.empty((len(a),74),dtype='<i2')
            out[:,:10]=key.view('<i2')
            out[:,10:]=(block/(v.trials//2)).astype('<f2').view('<i2')
            content=out.tobytes();digest.update(sha256(content).digest())
            with (dest/f'{i}.bin').open('xb')as f:f.write(content)
        if start==v.first or (i+16)%800==0:
            print(i+16,roots,arms,'branches',arms*v.trials,'moves',turns,'checked',checked,round(perf_counter()-first,2),flush=True)
    record=dict(args=vars(v),input=input_digest.hexdigest(),hash=digest.hexdigest(),roots=roots,arms=arms,branches=arms*v.trials,
                turns=turns,cpu_arms=checked,seconds=perf_counter()-first,
                head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    report.write_text(json.dumps(record,sort_keys=True,indent=2)+'\n',newline='\n')
    print('complete',record,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out')
    p.add_argument('first',type=int)
    p.add_argument('end',type=int)
    p.add_argument('--src',default='clouds')
    p.add_argument('--cpu',default='cloudref1')
    p.add_argument('--trials',type=int,default=128)
    p.add_argument('--block',type=int,default=4096)
    p.add_argument('--group',type=int,default=10)
    p.add_argument('--audit',type=float,default=.001)
    run(p.parse_args())
