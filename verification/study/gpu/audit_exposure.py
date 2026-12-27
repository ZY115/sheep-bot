"""Numerical equivalence of the exported CPU layers, independent of outcomes."""
from crisis import Risk, merit, digest
import numpy as np
import torch
import argparse
import json
from pathlib import Path
import subprocess
import tempfile


@torch.no_grad()
def validate(exe,weights,columns,n):
    with tempfile.TemporaryDirectory(dir=weights.parent) as temp:
        target=Path(temp)/'result'
        subprocess.run([exe,weights.with_suffix('.bin'),columns,target,str(n)],check=True)
        native=torch.from_numpy(np.fromfile(target,'<f4').reshape(n,6,15))
    x=torch.from_numpy(np.memmap(columns,'<f2','c',shape=(n,6,384))).float()
    valid=(x[:,:,380]>0)|(x[:,:,381]!=0)
    net=Risk()
    net.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True))
    net.eval()
    logits=torch.cat([net(a,m) for a,m in zip(x.split(768),valid.split(768))])
    value=merit(logits)
    assert torch.isfinite(native).all() and torch.isfinite(logits).all()
    different=0
    by_cut={}
    for cut in (0,.01,.03,.07,.15):
        def select(v):
            q=v.masked_fill(~valid[:,:,None],-100).clone()
            q[:,0]+=cut
            return q.argmax(1)
        a=select(value)
        b=select(native[:,:,8:])
        disagreement=(a!=b)
        different+=int(disagreement.sum())
        adjusted=value.clone()
        adjusted[:,0]+=cut
        gap=(adjusted.gather(1,a[:,None])-adjusted.gather(1,b[:,None])).squeeze(1)
        by_cut[str(cut)]=dict(changed=int(disagreement.sum()),
                             max_regret=float(gap.max()),
                             above_tolerance=int((gap>1.e-5).sum()))
        assert float(gap.max())<=1.e-5
    error=float((logits-native[:,:,:8]).abs()[valid].max())
    score=float((value-native[:,:,8:]).abs()[valid].max())
    assert error<.005 and score<.0005
    return dict(observations=n,options=int(valid.sum()),cuts=5,metrics=7,changed=different,by_cut=by_cut,
                largest_logit_error=error,largest_score_error=score,weights=digest(weights.with_suffix('.bin')),
                program=digest(exe))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',type=Path)
    p.add_argument('--exe',type=Path,default=Path('out/study/audit-exposure.exe'))
    p.add_argument('--data',type=Path,default=Path('out/study/crisis-dev'))
    p.add_argument('--count',type=int,default=8192)
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    torch.set_num_threads(2)
    result=validate(a.exe,a.model,a.data/'columns',a.count)
    print(result)
    if a.out:a.out.write_text(json.dumps(result,indent=2)+'\n')
