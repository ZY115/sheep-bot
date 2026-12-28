"""Export a small CPU scorer, input-major matrices for C++20."""
from pathlib import Path
import hashlib
import sys
import numpy as np
import torch


def export(src,dst):
    p=torch.load(src,map_location='cpu',weights_only=True)
    assert p['first.weight'].shape in [(64,80),(64,128),(64,192),(64,224),(64,256)]
    plus=p['first.weight'].shape[1]>=128
    side=p['first.weight'].shape[1]>=192
    tactical=p['first.weight'].shape[1]>=224
    district=p['first.weight'].shape[1]==256
    if side:p['side']=p['first.weight'][:,128:]
    if plus:
        assert not torch.any(p['prior'][80:])
        p['extra']=p['first.weight'][:,80:128]
        p['first.weight']=p['first.weight'][:,:80]
        p['prior']=p['prior'][:80]
    with dst.open('xb') as f:
        context='fuse.weight' in p
        capacity='shield' in p
        supply='supply' in p
        if district:assert capacity and not supply
        if supply:assert tactical and not capacity and 'links.project.weight' not in p and int(p['supply'])==1
        if capacity:assert tactical and 'links.project.weight' not in p and p['shield'].shape==(2,)
        f.write(b'LN%d%d'%(int(capacity)+2*int(supply)+2*int(district),1+int(context)+2*int(plus)+2*int(side)+2*int(tactical)))
        fields=['first.weight','first.bias','mid.weight','mid.bias','actor.weight','actor.bias',
                  'prior','critic.0.weight','critic.0.bias','critic.2.weight','critic.2.bias']
        if context:fields.append('fuse.weight')
        if plus:fields.append('extra')
        if side:fields.append('side')
        if capacity:fields.append('shield')
        for k in fields:
            t=p[k].numpy()
            if t.ndim==2:t=t.T
            assert np.isfinite(t).all()
            np.ascontiguousarray(t,dtype='<f4').tofile(f)
    print(dst,dst.stat().st_size,hashlib.sha256(dst.read_bytes()).hexdigest())
    if 'links.project.weight' in p:
        from messages import export as save_edges
        if not dst.name.startswith('player-'):raise ValueError('need player- prefix to name attention file')
        extra=dst.with_name(dst.name.replace('player-','links-',1))
        save_edges(p,extra)
        print(extra,extra.stat().st_size,hashlib.sha256(extra.read_bytes()).hexdigest())


if __name__=='__main__':
    for model in map(Path,sys.argv[1:]):
        export(model,model.with_suffix('.bin'))
