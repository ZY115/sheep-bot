"""Matched training observations. Changing one group of features here uses
reference geometry. These counterfactual scores never enter competition play.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from ppo import Player

def load(prefix,limit=0,width=192):
    if width not in (192,224):raise ValueError('Unexpected public observation width')
    states=np.memmap(str(prefix)+'.states',mode='r',dtype='<i4').reshape(-1,4)
    path=Path(str(prefix)+'.options')
    if path.stat().st_size!=int(states[:,2].sum(dtype=np.int64))*2*(width+128):
        raise ValueError('Incomplete corpus or feature width mismatch')
    if limit:states=states[:limit]
    sizes=states[:,2].astype(np.int64)
    assert 2<=sizes.min() and sizes.max()<=64
    rows=np.memmap(path,mode='c',dtype='<f2',shape=(int(sizes.sum()),width+128))
    return states,sizes,rows

@torch.no_grad()
def flat(player,x):
    code=torch.nn.functional.silu(player.first(x))
    z=torch.nn.functional.silu(player.mid(code))
    return player.actor(z).flatten()+x@player.prior

def best(scores,starts,sizes):
    maxima=np.maximum.reduceat(scores,starts)
    first=np.flatnonzero(scores==maxima.repeat(sizes))
    return first[np.searchsorted(first,starts)]

def compare(reference,logits,info):
    states,sizes,starts=info
    target=best(reference,starts,sizes)
    pick=best(logits,starts,sizes)
    delta=reference[target]-reference[pick]
    gap=delta>1.
    top=np.exp((logits-logits[pick].repeat(sizes))*.5)
    mass=np.add.reduceat(top,starts)
    rows=top[target]/mass
    p=np.exp((reference-reference[target].repeat(sizes))*.5)
    p/=np.add.reduceat(p,starts).repeat(sizes)
    cross=np.add.reduceat(p*(reference-logits)*.5,starts)
    lognorm=np.logaddexp.reduceat(.5*logits,starts)-np.logaddexp.reduceat(.5*reference,starts)
    return dict(states=len(states),agreed=int((target==pick).sum()),disagree_pp=round(100.*float(np.mean(target!=pick)),3),
                off_by_one=int(gap.sum()),mean_gap=float(np.mean(delta)),kl=float(np.mean(cross+lognorm)),
                mass=float(np.mean(rows)))

@torch.no_grad()
def diagnose(args):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    states,sizes,rows=load(args.data,args.limit)
    weights=torch.load(args.player,weights_only=True,map_location='cuda')
    player=Player(False,weights['first.weight'].shape[1]==128).cuda()
    player.load_state_dict(weights)
    d=player.first.in_features
    size=[0,1,2,13]
    # Height of released children (#49) is classified under support.
    height=[12,40,41,42,43,44,74]
    support=list(range(45,70))+[75,79]
    if d>80:
        height+=[83,87,96,97,98]
        support+=[80,81,82,84,85,86,*range(88,96),99,100,101,102,103,104,*range(120,128)]
    groups={'guessed':[],'exact_size':size,'exact_height':height,'exact_edges':support,
            'both':height+support,'both_size':height+support+size,'reference':list(range(d))}
    if d>80:groups.update(exact_history=list(range(112,120)))
    scores={k:[] for k in groups}
    for first in range(0,len(rows),131072):
        view=torch.from_numpy(rows[first:first+131072]).cuda().float()
        estimated,real=view[:,:d],view[:,192:192+d]
        for k,cols in groups.items():
            x=estimated.contiguous().clone()
            if cols:x[:,cols]=real[:,cols]
            scores[k].append(flat(player,x).cpu().numpy())
    scores={k:np.concatenate(a) for k,a in scores.items()}
    ref=scores['reference']
    result={'model':args.player.as_posix(),'input':args.data.as_posix(),
            'boards':int(len(np.unique(states[:,0]))),'candidates':len(rows)}
    starts=np.cumsum(sizes)-sizes
    for key,score in scores.items():
        result[key]=compare(ref,score,(states,sizes,starts))
        print(key,result[key])
    diffs=np.concatenate([np.abs(block[:,:128].astype(np.float32)-block[:,192:]).mean(0)[None]
              for block in np.array_split(rows,max(1,len(rows)//65536))])
    result['mean_abs']=diffs.mean(0).tolist()
    if args.out:
        with args.out.open('x') as out:json.dump(result,out,indent=2)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('player',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--limit',type=int,default=0)
    diagnose(p.parse_args())
