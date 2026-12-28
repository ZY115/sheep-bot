"""Cross-check the CUDA policy against real public packets from the Python judge."""
from course_cuda import *
from actor_train import restore
from swift import Policy
from foundation import paired,BITS
from control import M,U,S,R
import collections


def audit(teacher,label,src,num):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    student=Policy(label,teacher)
    width=student.width
    if width==256:
        from prospect_cuda import Preview,restore_deep
        model,info=restore_deep(teacher)
        camera=Preview()
    else:
        model,info=restore(teacher)
        camera=Camera()
    model.requires_grad_(False).eval()
    assert info['camera']==camera.key
    games,frames=group(src,0,num)
    count=collections.Counter()
    error=0.;offset=0
    gpu_frames=torch.tensor(frames,device=DEV)
    gpu_decks=torch.tensor(games,device=DEV)
    for d in games:
        tiles=[(a&127,(a>>7)&127,(a>>14)&255,(a>>26)&31)for a in d[4:4+d[1]].tolist()]
        b=paired.Board(tiles,1)
        take=torch.arange(offset,offset+d[2],device=DEV,dtype=torch.int32)
        c,x,m,e=camera.raw(gpu_decks,gpu_frames,take)
        assert not e.any()
        with torch.no_grad():y,v=model(c,x,m!=OUT)
        c,x,m,y,v=[t.cpu().numpy()for t in (c,x,m,y,v)]
        for t,f in enumerate(frames[offset:offset+d[2]]):
            z=f[35:50].view('<i2')
            s,ids=b.observe()
            a=int(z[7])
            assert len(s.bar)==z[0] and len(s.past)==z[5] and s.kinds==z[6]
            if len(s.tiles)<=122:
                n=student.run(s,{u for u,bit in BITS.items()if z[1]&bit})
                assert n==int((m[t]!=OUT).sum()) and n>0
                raw=np.ctypeslib.as_array(student.raw)
                k=(d[0],t)
                assert (raw[:64]==c[t]).all(),(k,np.where(raw[:64]!=c[t]))
                # Spare singles in Python are a count by symbol. Two copies
                # may share a public action. Compare their multiplicity too.
                lookup={}
                for j,h in enumerate(m[t,:n].tolist()):
                    if h<0:act=h
                    elif h>=1000:act=1000+ids.index(h-1000)
                    elif h in ids:act=ids.index(h)
                    else:act=-1-b.kind(h)
                    lookup.setdefault(act,[]).append(j)
                for j,code in enumerate(student.codes[:n]):
                    p=lookup[code].pop()
                    feat=raw[64+j*width:64+(j+1)*width]
                    assert (feat==x[t,p]).all(),(k,code,np.where(feat!=x[t,p]))
                    error=max(error,abs(student.results[j]-float(y[t,p])))
                error=max(error,float(np.max(np.abs(np.asarray(student.results[n:n+6])-v[t]))))
                assert error<.002,(error,k)
                count['compared']+=1;count['actions']+=n
                count['shelf']+=int(any(s.out)or any(u.x>=1000 for u in s.tiles))
                count['mixed']+=int(s.mixed)
                count['return']+=int(s.held>=0)
            else:count['outside']+=1
            if a==-101:
                from match import apply_item
                apply_item(b,M)
            elif a==-102:b.item(U)
            elif a==-103:
                after=d[356:].view('u1')
                b.item(S)
                b.colors=after[:b.n].tolist()
                for j in range(b.n):b.refresh(j)
            elif a>=1000:
                b.take(a-1000,seventh=True)
                b.item(R)
            else:b.take(a)
        b.check();assert b.remaining()==d[3]
        offset+=d[2]
    assert offset==len(frames) and all(count[k] for k in ('shelf','mixed','return'))
    print('verified',num,'teacher games',dict(count),'max absolute float32 error',error,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('teacher')
    p.add_argument('library')
    p.add_argument('--src',default='walks')
    p.add_argument('--games',type=int,default=64)
    a=p.parse_args()
    assert a.games%16==0
    audit(a.teacher,a.library,a.src,a.games)
