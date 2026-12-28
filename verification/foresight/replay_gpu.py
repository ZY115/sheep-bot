"""Verify CUDA transitions, including undo after shuffle and explicit revival."""
from course_cuda import *


def audit(atlas):
    code=source([*PUBLIC,'course_step.cu'])
    sim=Kernel(code,b'replay')
    check=torch.zeros(atlas.games,device=DEV,dtype=torch.int32)
    start=perf_counter()
    for k in range(0,atlas.games,512):
        sim.launch(min(512,atlas.games-k),THREADS,atlas.decks[k:],atlas.frames,atlas.opening[k:],check[k:])
    err=check.cpu().numpy()
    if err.any():
        ix=np.flatnonzero(err)
        print('mismatches',len(ix),list(zip(ix[:10].tolist(),err[ix[:10]].tolist())),flush=True)
        raise AssertionError('failed replay')
    a=atlas.frames[:,35:50].contiguous().view(torch.int16)
    cmd=a[:,7]
    print('matched',atlas.games,atlas.size,round(perf_counter()-start,3),'seconds',sha256(code).hexdigest(),
          {s:int((cmd==s).sum())for s in (-101,-102,-103)},
          'revive',int((cmd>=1000).sum()),'after wash undo',int(((cmd==-102)&(a[:,2]>0)).sum()),flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    audit(Atlas('walks',0,int(sys.argv[1])))
