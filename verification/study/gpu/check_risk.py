"""Verify the exported risk head with float32 CPU reference inference."""
import argparse
import subprocess
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
import torch
from risk import Set,Policy

@torch.no_grad()
def main(a):
    torch.set_num_threads(2)
    net=Policy().eval()
    net.load_state_dict(torch.load(a.net,map_location='cpu',weights_only=True))
    cases=Set(a.corpus)
    refs=[]
    with TemporaryDirectory(dir=a.corpus.parent) as tmp:
        inputs=Path(tmp)/'data'
        results=Path(tmp)/'results'
        with inputs.open('wb') as f:
            for start in range(0,cases.n,256):
                sizes=cases.sizes[start:start+256]
                x=np.zeros((len(sizes),int(sizes.max())+1,256),dtype='<f4')
                for i,n in enumerate(sizes):
                    off=cases.starts[start+i]
                    x[i,:n]=cases.data[off:off+n,2:].view('<f2')
                    f.write(int(n).to_bytes(4,'little'))
                    f.write(x[i,:n].tobytes())
                mask=torch.from_numpy(np.arange(x.shape[1])[None,:]<sizes[:,None])
                refs.append(net(torch.from_numpy(x),mask)[mask].numpy())
        subprocess.run([a.exe,a.net.with_suffix('.bin'),inputs,results],check=True)
        actual=np.fromfile(results,dtype='<f4').reshape(-1,5)
    expected=np.concatenate(refs)
    assert actual.shape==expected.shape and np.isfinite(expected).all() and np.isfinite(actual).all()
    delta=np.abs(actual-expected)
    print(cases.n,'states,',len(actual),'rows, max and p99 errors',float(delta.max()),float(np.quantile(delta,.99)))
    assert delta.max()<.002

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['exe','net','corpus']:p.add_argument(k,type=Path)
    main(p.parse_args())
