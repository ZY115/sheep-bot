"""Replay CPU View actions in CUDA. Check for judge drift and information leaks."""
from pathlib import Path
import argparse
import numpy as np
import torch
from ppo import Arena, Simulator

@torch.no_grad()
def compare(args):
    torch.set_num_threads(2)
    if args.district:args.capacity=True
    if args.links or args.capacity or args.supply:args.tactical=True
    if args.tactical:args.sky=True
    dim=288 if args.links else 256 if args.district else 224 if args.tactical else 192 if args.sky else 80
    rec=np.fromfile(args.frames,dtype='<i4').reshape(-1,286,dim+1)
    batch=len(rec)
    sim=Simulator(args.decks,batch,surface=True,relaxed=args.sky,sky=args.sky,tactical=args.tactical,
                  links=args.links,quadrants=args.quadrants,capacity=args.capacity,supply=args.supply,district=args.district)
    env=Arena(sim,None)
    index=torch.arange(batch,device='cuda')
    cases=index.int()
    data=torch.from_numpy(rec).cuda()
    fs=data.view(torch.float32)
    slot=data[:,:,0]
    stats=torch.zeros(3,device='cuda')
    mismatch=torch.zeros(dim,device='cuda')
    largest=torch.zeros_like(mismatch)
    for step in range(286):
        sim.step(env.prev,cases,env.obs,env.mask,env.status)
        active=slot[:,step]>=0
        ending=(slot[:,step]<0)&(slot[:,step-1]>=0) if step else torch.zeros_like(active)
        locations=sim.states[:,320:]==slot[:,step,None]
        pred=locations.int().argmax(1)
        env.prev.copy_(torch.where(active,pred,0))
        error=(active&((env.status[:,0]!=0)|~locations.any(1)))|(ending&(env.status[:,0]==0))
        stats[0]+=error.sum()+(env.status[:,3]!=0).sum()
        stats[1]+=active.sum()
        delta=(env.obs[index,pred]-fs[:,step,1:]).abs()*active[:,None]
        largest=torch.maximum(largest,delta.amax(0))
        mismatch+=(delta>1e-5).sum(0)
        stats[2]+=(delta>1e-5).any(1).sum()
    print('status / active / mismatched frames',stats.tolist())
    if args.capacity:
        valid=slot>=0
        z=fs[:,:,193:]
        complete=(z[:,:,27]>0)&valid
        constrained=(z[:,:,18:27]>0).any(2)&complete
        print('evaluated / rejected / chosen displaced',int(complete.sum()),int(valid.sum()-complete.sum()),int(constrained.sum()))
    print('different columns',[(i,int(n),round(v,6)) for i,(n,v) in
          enumerate(zip(mismatch.tolist(),largest.tolist())) if n])
    sim.states[:,0]=-1
    sim.step(env.prev,cases,env.obs,env.mask,env.status)
    saved=env.obs.clone()
    legal=env.mask.clone()
    tiles=sim.pool[:batch,2:].view(batch,288,19)
    count=tiles[:,:,3]
    shadows=(count>0)&(count<6)&(((tiles[:,:,17]>>((1<<count)-1))&1)==0)
    if args.quadrants:
        # For this check use an independent sufficient condition for being
        # hidden. At least 7 of 8 rows or columns have a single cover.
        coords=tiles[:,:,2].long()
        first=coords.gather(1,tiles[:,:,5].long())
        dx=((coords&127)-(first&127)).abs()
        dy=(((coords>>7)&127)-((first>>7)&127)).abs()
        shadows=(count>0)&(dx+dy<=1)
        assert int(shadows.sum())>=batch
    types=tiles[:,:,0]
    types[shadows]=((types+1)%sim.pool[:batch,1,None])[shadows]
    tiles[:,:,1][shadows]=99
    # Keep the physical footprints fixed. A change in position can alter
    # visibility. Remove only the unobserved stack length from those records.
    tiles[:,:,2][shadows]&=(1<<22)-1
    sim.states[:,0]=-1
    sim.step(env.prev,cases,env.obs,env.mask,env.status)
    assert torch.equal(env.obs,saved) and torch.equal(env.mask,legal)
    print('Invariant to changing',int(shadows.sum().item()),'hidden estimates, faces and pile lengths')
    assert stats[0].item()==0 and stats[2].item()==0

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--sky',action='store_true')
    p.add_argument('--quadrants',type=int,default=0,choices=range(17))
    p.add_argument('--tactical',action='store_true')
    p.add_argument('--links',action='store_true')
    p.add_argument('--capacity',action='store_true')
    p.add_argument('--district',action='store_true')
    p.add_argument('--supply',action='store_true')
    p.add_argument('frames',type=Path)
    p.add_argument('decks',type=Path)
    compare(p.parse_args())
