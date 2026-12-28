"""Use NVRTC bundled with PyTorch. No system CUDA toolkit or host compiler required."""
import ctypes as ct
from pathlib import Path
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROWS=288
WIDTH=2+19*ROWS


class Kernel:
    def __init__(self,source,entry=b'observe'):
        torch.cuda.init()
        lib=Path(torch.__file__).resolve().parent/'lib'
        self.nv=nv=ct.WinDLL(str(lib/'nvrtc64_120_0.dll'))
        self.cu=cu=ct.WinDLL('nvcuda.dll')
        def check(rc):
            if rc:
                detail=ct.c_char_p()
                cu.cuGetErrorString(rc,ct.byref(detail))
                raise RuntimeError(f'CUDA {rc}: {detail.value}')
        self.check=check
        prog=ct.c_void_p()
        if nv.nvrtcCreateProgram(ct.byref(prog),source,b'lanes.cu',0,None,None):
            raise RuntimeError('NVRTC creation failed')
        cc=torch.cuda.get_device_capability()
        flags=(ct.c_char_p*2)(f'--gpu-architecture=compute_{cc[0]}{cc[1]}'.encode(),b'--std=c++17')
        size=ct.c_size_t()
        rc=nv.nvrtcCompileProgram(prog,len(flags),flags)
        nv.nvrtcGetProgramLogSize(prog,ct.byref(size))
        log=ct.create_string_buffer(size.value)
        nv.nvrtcGetProgramLog(prog,log)
        if rc:raise RuntimeError(log.value.decode())
        if nv.nvrtcGetPTXSize(prog,ct.byref(size)):raise RuntimeError('PTX size failed')
        ptx=ct.create_string_buffer(size.value)
        if nv.nvrtcGetPTX(prog,ptx):raise RuntimeError('PTX failed')
        nv.nvrtcDestroyProgram(ct.byref(prog))
        self.module=ct.c_void_p()
        self.kernel=ct.c_void_p()
        check(cu.cuModuleLoadData(ct.byref(self.module),ptx))
        check(cu.cuModuleGetFunction(ct.byref(self.kernel),self.module,entry))

    def launch(self,blocks,threads,*args):
        pointers=[ct.c_void_p(x.data_ptr()) for x in args]
        values=(ct.c_void_p*len(args))(*[ct.addressof(p) for p in pointers])
        stream=ct.c_void_p(torch.cuda.current_stream().cuda_stream)
        self.check(self.cu.cuLaunchKernel(self.kernel,blocks,1,1,threads,1,1,0,stream,values,None))


class Simulator(Kernel):
    def __init__(self,dataset,batch,aggregate=False,limit=None,surface=False,relaxed=False,plus=False,sky=False,tactical=False,links=False,quadrants=0,capacity=False,supply=False,district=False):
        self.batch=batch
        if tactical and not sky:raise ValueError('Public graph required')
        if links and not tactical:raise ValueError('Links require the tactical actor')
        if capacity and (links or not tactical or not relaxed):raise ValueError('Capacity needs free public play')
        if supply and (links or capacity or not tactical or not relaxed):
            raise ValueError('Supply needs a free public player with a separate feature bank')
        if district and not capacity:raise ValueError('District requires the public capacity player')
        self.dim=288 if links else 256 if district else 224 if tactical else 192 if sky else 128 if plus else 80
        surface=surface or sky
        self.device=torch.device('cuda')
        self.states=torch.zeros((batch,384),dtype=torch.int32,device=self.device)
        self.states[:,0]=-1
        self.summary=None
        source=(HERE/'features.h').read_bytes()+b'\n'
        if quadrants:
            if quadrants not in range(1,17) or not sky:raise ValueError('Sensor mode needs public observations')
            source+=f'#define LANE_QUADRANTS {int(quadrants)}\n'.encode()
        if plus:
            if surface:raise ValueError('Support hypotheses require non-surface decks')
            source+=b'#define LANE_PLUS\n'+(HERE/'topology.h').read_bytes()+b'\n'
        if relaxed:source+=b'#define LANE_RELAXED\n'
        if surface:
            if aggregate:raise ValueError('The inventory and screen actors use different encoders')
            source+=b'#define LANE_SURFACE\n'+(HERE/'surface.h').read_bytes()+b'\n'
        if aggregate:
            source+=b'#define LANE_ESTIMATE\n'+(HERE/'summary.h').read_bytes()+b'\n'
            self.summary=torch.empty((batch,192),device=self.device,dtype=torch.int32)
        body=(HERE/'lanes.cu').read_bytes()
        if sky:
            if tactical:source+=b'#define LANE_TACTICAL\n'+(HERE/'outlook.h').read_bytes()+b'\n'
            if links:source+=b'#define LANE_LINKS\n'+(HERE/'relation.h').read_bytes()+b'\n'
            source+=b'#define LANE_SKY\n'+(HERE/'topology.h').read_bytes()+b'\n'
            if district:source+=b'#define LANE_DISTRICT\n'+(HERE/'district.h').read_bytes()+b'\n'
            if supply:source+=b'#define LANE_SUPPLY\n'+(HERE/'supply.h').read_bytes()+b'\n'
            body=body.replace(b'// SKYLINE_DATATYPE',(HERE/'sky.cu').read_bytes())
            if capacity:
                source+=b'#define LANE_CAPACITY\n'+(HERE/'capacity.h').read_bytes()+b'\n'
                body=body.replace(b'// CAPACITY_DATATYPE',(HERE/'space.cu').read_bytes())
        source+=body
        self.source=source
        self.starting=None
        super().__init__(source)
        self.pool=self.load(dataset,limit)
        # A surface deck reserves the high bits of the load field for public
        # depth. A normal deck has height and load only.
        if bool(self.pool[0,4].item()>255)!=surface:
            raise ValueError('Deck type and actor do not match')

    def load(self,dataset,limit=None):
        a=np.memmap(dataset,mode='c',dtype='<i4').reshape(-1,WIDTH)
        if limit is not None:a=a[:limit]
        if not len(a) or not (a[:,0].min()>0 and a[:,0].max()<=ROWS and a[:,1].max()<=20):
            raise ValueError(dataset)
        return torch.from_numpy(a).to(self.device)

    def step(self,prev,reset,features,legal,status):
        args=(self.pool,self.states,prev,reset,features,legal,status)
        assert all(x.is_cuda and x.is_contiguous() for x in args)
        assert all(x.dtype==torch.int32 for x in args[:4])
        assert all(x.dtype==torch.float32 for x in args[4:])
        assert [x.numel() for x in args[2:]]==[self.batch*k for k in (1,1,64*self.dim,64,4)]
        if self.starting is not None:args=(*args,self.starting[self.pool.data_ptr()])
        if self.summary is not None:args=(*args,self.summary)
        self.launch(self.batch,320,*args)


if __name__=='__main__':
    import sys,time
    B=2048
    sim=Simulator(sys.argv[1],B)
    def empty(*shape):
        return torch.empty((B,*shape),device='cuda')
    x,mask,z=empty(64,80),empty(64),empty(4)
    choose=torch.zeros(B,dtype=torch.int32,device='cuda')
    track=[]
    for k in range(1024):
        sim.step(choose,torch.randint(len(sim.pool),(B,),dtype=torch.int32,device='cuda'),x,mask,z)
        if k==0:
            print(mask.sum(1)[:8],x[0,0],flush=True)
            t=time.monotonic()
        score=2*x[:,:,40]+x[:,:,27]+x[:,:,68]+2*x[:,:,72]+3*x[:,:,54]+3*x[:,:,78]
        choose=score.masked_fill(mask==0,-1e9).argmax(1).int()
        track.append(z.clone())
    results=torch.cat(track)
    print(results[:3], 'errors',results[:,3].sum().item(),'wins',(results[:,0]>0).sum().item(),
          'losses',(results[:,0]<0).sum().item(),'overflow',(results[:,2]>64).sum().item(),
          'steps/sec',B*1024/(time.monotonic()-t))
