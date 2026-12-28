"""Cross-check exported pause probabilities using public projected inputs."""
from pathlib import Path
import argparse
import json
import subprocess
from tempfile import TemporaryDirectory
import numpy as np
import torch
from pause import Data,model,logits,scores,sha


@torch.no_grad()
def audit(a):
    torch.set_num_threads(2)
    data=Data(a.test,a.check,a.games)
    net=model().eval()
    net.load_state_dict(torch.load(a.weights,map_location='cpu',weights_only=True))
    binary=a.weights.with_suffix('.bin')
    with TemporaryDirectory(dir=a.test) as tmp:
        file=Path(tmp)/'predictions'
        subprocess.run([a.exe,binary,a.test/'records',file,str(data.n)],check=True)
        observed=np.fromfile(file,dtype='<f4').reshape(-1,5)
        expected=torch.cat([scores(logits(net,x.float())) for x in data.x.split(2048)]).numpy()
        assert len(observed)==data.n and np.isfinite(observed).all()
        assert np.all(observed[:,:2]>=observed[:,1:3]) and np.all(observed[:,2]>=observed[:,3:5].max(1))
        diff=np.abs(expected-observed)
        assert diff.max()<.0001
        cuts=np.array([1,5,10,30,50,100,150,200,400,1000],dtype=np.float32)*.0001
        disagreements=[int(((expected>c)!=(observed>c)).sum()) for c in cuts]
        report=dict(exe=sha(a.exe),coefficients=sha(binary),source=data.info,
                    maximum_error=float(diff.max()),p99=float(np.quantile(diff,.99)),
                    discrepancies=disagreements,cutoffs=cuts.tolist())
    print(json.dumps(report))
    if a.output:
        with a.output.open('x') as f:json.dump(report,f,indent=2);f.write('\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('weights',type=Path)
    p.add_argument('--test',type=Path,default=Path('out/study/lag-check'))
    p.add_argument('--check',type=Path,default=Path('out/study/duals-check'))
    p.add_argument('--exe',type=Path,default=Path('out/study/check-pause.exe'))
    p.add_argument('--output',type=Path)
    p.add_argument('--games',type=int)
    audit(p.parse_args())
