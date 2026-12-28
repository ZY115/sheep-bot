"""Compare independent C++ and tensor implementations on the same plans."""
import argparse
from pathlib import Path
import json
import subprocess
import numpy as np
import torch
from batch import Horizon,Plans,select,sha,M

@torch.no_grad()
def run(a):
    torch.set_num_threads(2)
    data=Plans(a.data)
    ids=np.random.default_rng(a.seed).choice(data.count,min(data.count,a.sample),replace=False)
    ix=torch.tensor(ids)
    lengths=data.length[ix]
    valid=data.age[None,:]<lengths[:,None]
    X=data.x[(data.first[ix,None]+data.age[None,:]).masked_fill(~valid,0)].float()
    X.masked_fill_(~valid.unsqueeze(2),0)
    orig=a.file.with_suffix('.pt')
    net=Horizon().eval()
    net.load_state_dict(torch.load(orig,map_location='cpu',weights_only=True))
    weights=a.file.with_suffix('.bin')
    args=json.loads((a.file.parent/'args.json').read_text())
    reports=json.loads((a.file.parent/'report.json').read_text())
    h=next(r for r in reports if r['epoch']==int(a.file.stem.split('-')[-1]))
    assert sha(weights)==h['weights'] and args['check']==data.report
    z=net(X).softmax(-1)
    truth=torch.stack([select(z,valid,c*1.e-6,r) for r in [0.,.5,1.] for c in [100,500,2500]],1).numpy()+1
    raw=bytearray()
    for n,x in zip(lengths.tolist(),X.numpy()):
        raw.extend(n.to_bytes(4,'little'))
        raw.extend(x[:n].astype('<f4').tobytes())
    reply=subprocess.run([a.exe,weights],input=raw,stdout=subprocess.PIPE,check=True).stdout
    computed=np.zeros(z.shape,dtype=np.float32)
    choices=np.zeros_like(truth)
    offset=0
    for k,n in enumerate(lengths.tolist()):
        computed[k,:n]=np.frombuffer(reply,dtype='<f4',count=n*6,offset=offset).reshape(n,6)
        offset+=n*24
        choices[k]=np.frombuffer(reply,dtype='<i4',count=9,offset=offset)
        offset+=36
    assert offset==len(reply)
    diff=np.abs(computed[valid.numpy()]-z[valid].numpy())
    assert np.isfinite(diff).all()and diff.max()<5.e-5
    assert np.all((1<=choices)&(choices<=lengths.numpy()[:,None]+1))
    gap=(choices!=truth).sum(0)
    # Where float order changes a near tie, check both policy utilities
    # with the independent tensor implementation.
    error=[]
    for j,(r,c) in enumerate((r,c)for r in [0.,.5,1.]for c in [100,500,2500]):
        u=z[:,:,5].numpy()*r-z[:,:,4].numpy()+np.arange(1,M+1)*c*1.e-6
        table=np.concatenate([np.zeros((len(ids),1)),u],1)
        a0=table[np.arange(len(ids)),choices[:,j]-1]
        b0=table[np.arange(len(ids)),truth[:,j]-1]
        error.append(float(np.max(np.abs(b0-a0))))
    assert max(error)<=4*float(diff.max())+1.e-7
    result=dict(source=sha(Path(__file__)),exe=sha(a.exe),weights=sha(weights),data=data.report['files']['batch/records'],
                seed=a.seed,plans=len(ids),prefixes=int(valid.sum()),probabilities=int(diff.size),
                max_error=float(diff.max()),changed=gap.tolist(),comparisons=int(choices.size),max_regret=max(error))
    print(result,flush=True)
    if a.to:
        with a.to.open('x')as f:json.dump(result,f,indent=2);f.write('\n')


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    p=argparse.ArgumentParser()
    p.add_argument('file',type=Path)
    p.add_argument('--data',type=Path,default=Path('out/study/batch2'))
    p.add_argument('--sample',type=int,default=8192)
    p.add_argument('--seed',type=int,default=537688911)
    p.add_argument('--exe',type=Path,default=Path('out/study/check-batch.exe'))
    p.add_argument('--to',type=Path)
    run(p.parse_args())
