"""Check a one-move switch, followed by the very same blind policy.

Every labelled action was tried from the same pre-click observation. The
groups of actions are sampled along that policy's paths. Counts of switched
sites do not estimate a full-episode lift for repeated intervention.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from crisis import Examples, Risk, TARGETS, assess, digest


def audit(data, earlier):
    x=data.x
    partial=Examples(earlier)
    assert len(x)>=partial.n and data.meta['config']['seed']==partial.meta['config']['seed']
    a=np.fromfile(data.folder/'rows','<i4').reshape(-1,35)
    b=np.fromfile(earlier/'rows','<i4').reshape(-1,35)
    assert np.array_equal(a[:partial.n,:11],b[:,:11])
    assert np.array_equal(x[:partial.n],partial.x)
    assert np.array_equal(data.valid,data.blind>=0)
    assert np.all((data.truth[:,:,-1]==1)|(data.blind!=1))
    y=data.truth
    alt=(y[:,:,-1]==1)&(y[:,0,None,-1]==0)
    gain=(data.blind==1)&(data.blind[:,0,None]==0)
    hard=alt.any(1)
    success=(alt&gain).any(1)
    best=np.argmax(alt[hard],axis=1)
    return dict(checked_games=partial.gamecount,checked_states=partial.n,
                opportunity=int(gain.any(1).sum()),saved_options=int(gain.sum()),
                forced=int(hard.sum()),forced_games=int(len(np.unique(data.games[hard]))),
                forced_by_slot=np.bincount(data.slot[hard],minlength=7).tolist(),
                first_success_by_rank=np.bincount(best,minlength=6).tolist(),
                realized=int(success.sum()),realized_games=int(len(np.unique(data.games[success]))),
                realized_by_slot=np.bincount(data.slot[success],minlength=7).tolist())


def main(args):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    data=Examples(args.check)
    out=dict(metadata=data.meta,targets=TARGETS,audit=audit(data,args.partial),models={})
    print(out['audit'])
    for p in args.models:
        model=Risk().cuda()
        model.load_state_dict(torch.load(p,weights_only=True,map_location='cuda'))
        loss,stats=assess(model,data,2048)
        out['models'][p.as_posix()]=dict(weights=digest(p.with_suffix('.bin')),
                                       loss=loss.tolist(),records=stats)
        for key in ('m0g3w6c30','m0g3w6c70','m1g3w6c30'):
            print(p.parent.name,key,stats[key])
    with args.out.open('x') as f:
        json.dump(out,f,indent=2,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('check',type=Path)
    a.add_argument('partial',type=Path)
    a.add_argument('out',type=Path)
    a.add_argument('models',nargs='+',type=Path)
    main(a.parse_args())
