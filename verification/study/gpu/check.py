"""Independent host-side checks for each step and the reset between episodes."""
from pathlib import Path
import argparse
import numpy as np
import torch
from cuda import Simulator,WIDTH


def validate(file,count):
    sim=Simulator(file,count)
    data=np.memmap(file,dtype=np.int32,mode='r').reshape(-1,WIDTH)[:count]
    device='cuda'
    reset=torch.arange(count,device=device,dtype=torch.int32)
    x=torch.empty(count,64,80,device=device)
    legal=torch.empty(count,64,device=device)
    status=torch.empty(count,4,device=device)
    prev=torch.zeros(count,device=device,dtype=torch.int32)
    # Same game restarts immediately. Compare every legal set to the CPU
    # enumerator, including the terminal action and the first step after reset.
    choice=[]
    nsteps=296
    torch.manual_seed(15299)
    for k in range(nsteps):
        sim.step(prev,reset,x,legal,status)
        noise=torch.rand_like(legal)
        score=2*x[:,:,40]+x[:,:,27]+x[:,:,68]+2*x[:,:,72]+3*x[:,:,54]+3*x[:,:,78]+noise
        prev=score.masked_fill(legal==0,-1e8).argmax(1).int()
        choice.append((sim.states[:,320:].clone(),prev.clone(),status.clone(),x[:,0,:16].clone()))
    move,action,end,features=[torch.stack(group).cpu().numpy() for group in zip(*choice)]
    trials=wins=lost=0
    for lane,row in enumerate(data):
        n,k=row[:2]
        fields=row[2:].reshape(288,19)[:n]
        typ=fields[:,0]
        blocked=fields[:,3].copy()
        bar=[]
        left=n
        gone=np.zeros(n,dtype=np.bool_)
        for j in range(nsteps):
            result=0
            if j:
                i=move[j-1,lane,action[j-1,lane]]
                assert i>=0 and not gone[i] and not blocked[i]
                gone[i]=True
                for u in fields[i,11:11+fields[i,4]]:
                    blocked[u]-=1
                bar.append(typ[i])
                if bar.count(typ[i])==3:bar=[t for t in bar if t!=typ[i]]
                left-=1
            assert len(bar)<7 and np.all(blocked>=0)
            bright=np.flatnonzero(~gone&(blocked==0))
            hits=[i for i in bright if bar.count(typ[i])==2]
            if not left or (len(bar)==6 and not hits):
                assert left or not bar
                wins+=int(not left)
                lost+=int(left>0)
                result=-1 if left else 1
                assert left==end[j,lane,1]
                blocked=fields[:,3].copy()
                gone[:]=False
                left=n
                bar=[]
                bright=np.flatnonzero(blocked==0)
                hits=[]
            assert end[j,lane,0]==result and not end[j,lane,3]
            expect=hits if hits else bright
            assert np.array_equal(move[j,lane,:len(expect)],expect)
            assert np.all(move[j,lane,len(expect):]==-1)
            assert end[j,lane,2]==len(expect)
            assert abs(features[j,lane,0]*160-left)<1e-4
            assert abs(features[j,lane,3]*3-len(bar))<1e-4
            trials+=1
    print('Checked',trials,'legal sets and trays,',wins,'wins,',lost,'losses')
    # Changing every currently hidden label must leave the observation fixed.
    sim.states[:,0]=-1
    sim.step(prev,reset,x,legal,status)
    saved=x.clone()
    mask=legal.clone()
    a=sim.pool[:count,2:].reshape(count,288,19)
    hidden=(a[:,:,3]>0)&((a[:,:,17]>>((1<<a[:,:,3])-1)&1)==0)&(a[:,:,3]<6)
    a[:,:,0]=torch.where(hidden,(a[:,:,0]+1)%sim.pool[:count,1,None],a[:,:,0])
    sim.states[:,0]=-1
    sim.step(prev,reset,x,legal,status)
    assert torch.equal(x,saved) and torch.equal(legal,mask)
    print('Initial observations invariant after relabeling',hidden.sum().item(),'hidden tiles')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('check',type=Path)
    p.add_argument('--count',type=int,default=96)
    a=p.parse_args()
    validate(a.check,a.count)
