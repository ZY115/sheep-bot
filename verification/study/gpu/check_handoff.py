"""Diagnose reset reproducibility at fixed prefixes, before any PPO update."""
import argparse
from copy import copy
import hashlib
import json
from pathlib import Path
import torch
from cuda import Kernel,Simulator
from mirror import read,sha
from paired_returns import graph,lift
from partnership import Partnership
from ppo import Arena


@torch.no_grad()
def check(a):
    torch.backends.cuda.matmul.allow_tf32=True
    torch.manual_seed(a.seed)
    torch.set_num_threads(2)
    policy=Partnership(read(a.opening,True),read(a.partner,False),'partner',0.).cuda().eval()
    sim=Simulator(a.decks,a.batch,limit=a.count,relaxed=True,sky=True,tactical=True,capacity=True)
    lift(sim,a.height)
    b=a.batch
    first=Arena(sim,policy)
    second=copy(sim)
    second.states=torch.zeros_like(sim.states)
    kernel=Kernel(b'#define LANE_HANDOFF\n'+sim.source)
    starts=torch.empty((b,320),device='cuda',dtype=torch.int32)
    second.starting={sim.pool.data_ptr():starts}
    second.launch=kernel.launch
    other=Arena(second,policy)
    ids=torch.arange(b,dtype=torch.int32,device='cuda')
    initial=ids.clone()
    ended=torch.zeros(b,device='cuda',dtype=torch.bool)
    errors=torch.zeros_like(ended)
    raw=torch.empty_like(first.obs)
    retry=torch.empty_like(other.obs)
    def play():
        sim.step(first.prev,initial,first.obs,first.mask,first.status)
        ended.logical_or_(first.status[:,0]!=0)
        errors.logical_or_((first.status[:,3]!=0)|(first.status[:,2]>64))
        valid=first.mask.bool()
        raw.copy_(first.obs)
        sim.restore(first.obs,valid)
        first.prev.copy_(policy(first.obs,valid)[0].argmax(1))
    def repeat():
        second.states[:,0]=-1
        second.step(other.prev,ids,other.obs,other.mask,other.status)
        retry.copy_(other.obs)
        valid=other.mask.bool()
        second.restore(other.obs,valid)
        other.prev.copy_(policy(other.obs,valid)[0].argmax(1))
    playgraph,_=graph(play)
    starts.copy_(sim.states[:,:320])
    verify,_=graph(repeat)
    assert len(sim.pool)==a.count and a.count%b==0
    totals=torch.zeros(8,device='cuda',dtype=torch.int64)
    maxima=torch.zeros((2,sim.dim),device='cuda')
    def compare():
        eligible=~ended
        masks=(first.mask!=other.mask).any(1)
        memory=(sim.states!=second.states).any(1)
        codes=(other.status[:,0]!=0)|(other.status[:,3]!=0)|(other.status[:,2]!=first.status[:,2])
        x=(raw-retry).abs().masked_fill(ended[:,None,None],0)
        y=(first.obs-other.obs).abs().masked_fill(ended[:,None,None],0)
        values=torch.stack([x.amax((0,1)),y.amax((0,1))])
        maxima.copy_(torch.maximum(maxima,values))
        flags=[eligible,masks,memory,codes,(x!=0).flatten(1).any(1),(y!=0).flatten(1).any(1),
               first.prev!=other.prev,errors]
        totals.add_(torch.stack([(m&eligible).sum() for m in flags[:-1]]+[errors.sum()]))
    metrics,_=graph(compare)
    maxima.zero_()
    totals.zero_()
    for j in range(0,a.count,b):
        initial.copy_(ids+j)
        ended.zero_()
        errors.zero_()
        sim.states[:,0]=-1
        for _ in range(a.turn+1):playgraph.replay()
        starts.copy_(sim.states[:,:320])
        for _ in range(a.repeat):
            verify.replay()
            metrics.replay()
    cols=[]
    for row in maxima.tolist():
        cols.append({str(i):x for i,x in enumerate(row) if x!=0})
    names=('live','masks','states','status','raw','lifted','moves','errors')
    checks=dict(zip(names,totals.tolist()))
    data=dict(args=vars(a),comparisons=checks,raw=cols[0],lifted=cols[1],
              kernel=hashlib.sha256(sim.source).hexdigest(),audit=sha(__file__),torch=torch.__version__,
              inputs={str(p):sha(p)for p in (a.decks,a.opening,a.partner,a.height)})
    with a.out.open('x')as f:json.dump(data,f,default=str,indent=2)
    print(checks,cols,flush=True)
    if any(checks[x]for x in names[1:]):raise AssertionError('Reset comparison failed')


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--count',type=int,default=65536)
    p.add_argument('--repeat',type=int,default=16)
    p.add_argument('--turn',type=int,default=48)
    p.add_argument('--seed',type=int,default=972620249)
    p.add_argument('--batch',type=int,default=256)
    p.add_argument('--decks',type=Path,default=Path('out/study/rival-large.bin'))
    p.add_argument('--opening',type=Path,default=Path('out/study/room2/player-6500.pt'))
    p.add_argument('--partner',type=Path,default=Path('out/study/vision1/player-16000.pt'))
    p.add_argument('--height',type=Path,default=Path('out/study/hs1/height-24.pt'))
    a=p.parse_args()
    assert not a.out.exists()and a.count>0 and a.repeat>0 and 0<a.turn<286
    check(a)
