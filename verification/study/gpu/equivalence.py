"""Replay selected C++ actions on the GPU. Require exact masks, inventory
and action features (up to float roundoff) as well as matching exported heads.
"""
import argparse
from pathlib import Path
import numpy as np
import torch
from ppo import Simulator,Player,Arena
from critic import Predictor

@torch.no_grad()
def compare(args):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    # CPU builds through equal4 wrote 80 floats per action. Keep those
    # recordings explicitly readable without guessing ambiguous file sizes.
    stride=80 if args.legacy else 128
    rec=np.fromfile(args.frames,dtype='<i4').reshape(-1,286,198+stride)
    batch=len(rec)
    def get(what,path):
        state=torch.load(path,weights_only=True,map_location='cuda')
        net=(what('fuse.weight' in state,state['first.weight'].size(1)==128) if what==Player else what()).cuda().eval()
        net.load_state_dict(state)
        return net
    player=get(Player,args.player)
    dim=player.first.in_features
    assert dim<=stride
    sim=Simulator(args.decks,batch,aggregate=True,relaxed=args.relaxed,plus=dim==128)
    estimator=get(Predictor,args.value)
    env=Arena(sim,player)
    index=torch.arange(batch,device='cuda')
    cases=index.int()
    data=torch.from_numpy(rec).cuda()
    fs=data.view(torch.float32)
    slot=data[:,:,0]
    counts=torch.zeros(5,device='cuda')
    total=0
    for step in range(286):
        sim.step(env.prev,cases,env.obs,env.mask,env.status)
        active=slot[:,step]>=0
        ending=(slot[:,step]<0)&(slot[:,step-1]>=0) if step else torch.zeros_like(active)
        locations=sim.states[:,320:]==slot[:,step,None]
        pred=locations.int().argmax(1)
        env.prev.copy_(torch.where(active,pred,0))
        error=(active&((env.status[:,0]!=0)|~locations.any(1)))|(ending&(env.status[:,0]==0))
        counts[0]+=error.sum()+(env.status[:,3]!=0).sum()
        counts[1]+=((data[:,step,1:193]!=sim.summary)&active[:,None]).sum()
        current=env.obs[index,pred]
        counts[2]=torch.maximum(counts[2],((current-fs[:,step,193:193+dim]).abs()*active[:,None]).max())
        logits,_=player(env.obs,env.mask.bool())
        counts[3]=torch.maximum(counts[3],((logits[index,pred]-fs[:,step,-5]).abs()*active).max())
        probs=estimator(sim.summary).sigmoid()
        counts[4]=torch.maximum(counts[4],((probs-fs[:,step,-4:]).abs()*active[:,None]).max())
        total+=active.sum()
    errors=counts.tolist()
    print('active',int(total.item()),'status / inventory / feature / policy / value',errors)
    assert not errors[0] and not errors[1] and errors[2]<1e-5 and errors[3]<.002 and errors[4]<1.e-4

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--relaxed',action='store_true')
    p.add_argument('--legacy',action='store_true')
    for field in ['frames','decks','player','value']:p.add_argument(field,type=Path)
    compare(p.parse_args())
