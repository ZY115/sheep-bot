"""Compare the CUDA recognition variants step for step with the Python judge."""
from aperture import *
from swift import Policy
from foundation import paired,BITS
from control import M,U,S,R
from match import apply_item
import conditions


def replay(name,lib,mode,grant,games,forget):
    assert 0<games<=1024
    pool=openings('walks',0,1)
    net,meta=model(name)
    policy=Policy(lib,name)
    sim=Field(games,policy.width==256,mode,forget)
    sim.prepare(pool,grant)
    ids=sim.ix[:games]
    boards=[]
    cfg=SimpleNamespace(mask=mode,salt=0)
    for d in pool.decks[:games].cpu().numpy():
        cells=[(t&127,(t>>7)&127,(t>>14)&255,(t>>26)&31)for t in d[4:4+d[1]].tolist()]
        b=paired.Board(cells,1)
        conditions.initialize(b,cfg)
        boards.append(b)
    assert policy.width==len(net.am)
    sim.open(pool,ids,ids+1393,torch.zeros_like(ids))
    picks=torch.full_like(ids,IDLE)
    played=Counter()
    with torch.no_grad():
        for step in range(380):
            c,x,m=sim.step(ids,picks)
            sim.test(games)
            c,x,m=(t.cpu().numpy() for t in (c,x,m))
            status=sim.scores.cpu().numpy()
            if (picks==-103).any():
                after=sim.states[:,356:444].view(torch.uint8).cpu().numpy()
            moves=picks.cpu().tolist()
            decisions=[]
            for j,b in enumerate(boards):
                a=moves[j]
                if a!=IDLE:
                    if a==-101:apply_item(b,M);played['M']+=1
                    elif a==-103:
                        b.item(S)
                        if forget:b.last=None
                        b.colors=after[j,:b.n].tolist()
                        for u in range(b.n):b.refresh(u)
                        played['S']+=1
                    elif a==-102:b.item(U);played['U']+=1
                    elif a>=1000:
                        b.take(a-1000,seventh=True);b.item(R)
                        played['R']+=1
                    else:b.take(a)
                    b.check()
                assert b.remaining()==status[j,1]
                if not b.remaining():
                    assert status[j,0]==1
                    decisions.append(IDLE)
                    continue
                stock={v for v,t in BITS.items()if grant&t and v not in b.used}
                s,indices=b.observe()if mode=='default' else conditions.observe(b,mode)
                n=policy.run(s,stock)
                assert n==int((m[j]!=OUT).sum()),(j,step,n,m[j,:8])
                if not n:
                    assert status[j,0]==2
                    decisions.append(IDLE)
                    continue
                assert not status[j,0]
                raw=np.ctypeslib.as_array(policy.raw)
                assert np.array_equal(raw[:64],c[j]),(j,step,np.where(raw[:64]!=c[j]))
                marks=Counter()
                for i,code in enumerate(m[j,:n].tolist()):
                    if code>=1000:k=1000+indices.index(code-1000)
                    elif code<0:k=code
                    elif code in indices:k=indices.index(code)
                    else:k=-1-b.kind(code)
                    marks[k,x[j,i].tobytes()]+=1
                for i,k in enumerate(policy.codes[:n]):
                    f=raw[64+i*policy.width:64+(i+1)*policy.width]
                    marks[k,f.tobytes()]-=1
                assert not any(marks.values()),(j,step,'action projection')
                played['turns']+=1;played['actions']+=n
                best=policy.codes[int(np.argmax(policy.results[:n]))]
                if best in (-101,-102,-103):decisions.append(best)
                elif best>=1000:decisions.append(1000+b.resolve(best-1000,indices))
                else:decisions.append(b.resolve(best,indices))
            if all(v==IDLE for v in decisions):break
            picks=torch.tensor(decisions,device=DEV,dtype=torch.int32)
        else:raise AssertionError('too many turns')
    print(mode,grant,'forget',forget,games,dict(played),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--modes',nargs='+',default=['default','limited','bright','binary','strict','nopile'])
    p.add_argument('--games',default=24,type=int)
    p.add_argument('--grant',default=15,type=int)
    p.add_argument('--name',default='pathway')
    p.add_argument('--lib',default='prospect1')
    a=p.parse_args()
    torch.set_num_threads(1)
    for mask in a.modes:
        replay(a.name,a.lib,mask,a.grant,a.games,False)
    replay(a.name,a.lib,'limited',a.grant,a.games,True)
