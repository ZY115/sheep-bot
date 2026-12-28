"""Cross-check the portable C++ ranker against unrounded PyTorch logits."""
import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import numpy as np
import torch
from distortion import load
from ppo import Player

@torch.no_grad()
def main(a):
    torch.set_num_threads(2)
    params=torch.load(a.player,map_location='cpu',weights_only=True)
    d=params['first.weight'].shape[1]
    links='links.project.weight' in params
    net=Player('fuse.weight' in params,d>=128,d>=192,d==224,links,'shield' in params).eval()
    rng=np.random.default_rng(22061)
    net.load_state_dict(params)
    _,sizes,rows=load(a.data,a.limit,224 if a.tactical else 192)
    if d>rows.shape[1]-128:raise ValueError('Missing public inputs')
    starts=sizes.cumsum()-sizes
    refs=[]
    with TemporaryDirectory(dir=a.data.parent) as tmp:
        inputs=Path(tmp)/'x'
        scores=Path(tmp)/'s'
        with inputs.open('wb') as f:
            for first in range(0,len(sizes),256):
                block=sizes[first:first+256]
                pad=np.zeros((len(block),int(block.max())+1,d),dtype='<f4')
                for i,n in enumerate(block):
                    off=starts[first+i]
                    pad[i,:n]=rows[off:off+n,:d]
                    f.write(int(n).to_bytes(4,'little'))
                    f.write(pad[i,:n].tobytes())
                    if links:
                        if i==0:edge=np.zeros((*pad.shape[:2],pad.shape[1]),dtype=np.uint8)
                        edge[i,:n,:n]=rng.integers(0,128,(n,n),dtype=np.uint8)
                        np.fill_diagonal(edge[i,:n,:n],128)
                        f.write(edge[i,:n,:n].tobytes())
                mask=torch.from_numpy(np.arange(pad.shape[1])[None,:]<block[:,None])
                if links:pad=np.concatenate((pad,edge),2)
                x=torch.from_numpy(pad)
                logits,_=net(x,mask)
                if links:
                    perm=torch.from_numpy(rng.permutation(pad.shape[1]))
                    y=torch.cat((x[:,perm,:224],x[:,perm,224:][:,:,perm]),2)
                    replay,_=net(y,mask[:,perm])
                    assert (logits[:,perm]-replay).abs().max()<.001
                refs.append(logits[mask].numpy())
        extra=[a.player.with_name(a.player.stem.replace('player-','links-')+'.bin')] if links else []
        subprocess.run([a.exe,a.player.with_suffix('.bin'),inputs,scores,*extra],check=True)
        cpu=np.fromfile(scores,dtype='<f4')
    ref=np.concatenate(refs)
    assert cpu.shape==ref.shape and np.isfinite(cpu).all() and np.isfinite(ref).all()
    delta=np.abs(cpu-ref)
    gap=[]
    diff=0
    for offset,n in zip(starts,sizes):
        z=slice(offset,offset+n)
        i=cpu[z].argmax()
        diff+=int(i!=ref[z].argmax())
        gap.append(ref[z].max()-ref[z][i])
    print('max and p99 abs. errors',float(delta.max()),np.quantile(delta,.99),
          'argmax disagreements',diff,'largest disagreement gap',float(max(gap)))
    assert max(gap)<.0005 and delta.max()<.001

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['exe','player','data']:p.add_argument(k,type=Path)
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--tactical',action='store_true',help='Corpus includes inventory certificates')
    main(p.parse_args())
