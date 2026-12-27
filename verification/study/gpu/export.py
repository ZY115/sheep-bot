"""Export a small CPU scorer, input-major matrices for C++20."""
from pathlib import Path
import hashlib
import sys
import numpy as np
import torch


def export(src,dst):
    p=torch.load(src,map_location='cpu',weights_only=True)
    with dst.open('xb') as f:
        context='fuse.weight' in p
        f.write(b'LN02' if context else b'LN01')
        fields=['first.weight','first.bias','mid.weight','mid.bias','actor.weight','actor.bias',
                  'prior','critic.0.weight','critic.0.bias','critic.2.weight','critic.2.bias']
        for k in fields+(['fuse.weight'] if context else []):
            t=p[k].numpy()
            if t.ndim==2:t=t.T
            assert np.isfinite(t).all()
            np.ascontiguousarray(t,dtype='<f4').tofile(f)
    print(dst,dst.stat().st_size,hashlib.sha256(dst.read_bytes()).hexdigest())


if __name__=='__main__':
    for model in map(Path,sys.argv[1:]):
        export(model,model.with_suffix('.bin'))
