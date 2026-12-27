"""Export the selected model, check all independent discordant pairs,
plus equal-ending examples, extreme values and half-precision ties."""
import argparse
from pathlib import Path
import struct
import json
import subprocess
import tempfile
import numpy as np

from contrast import B,D,signature,column
from contrast_report import predict


def check(src,features,report,exe):
    proof=json.loads((report/'report.json').read_text())
    key=proof['selected']
    model=src.parent/key
    info=proof['models'][key]
    assert signature(model/'trees.txt')==info['trees']
    lines=(model/'trees.txt').read_text().splitlines()[:1+info['round']]
    assert (report/'best.txt').read_text().splitlines()==lines
    bits,bias=lines[0].split()
    depth=int(bits)
    file=report/f'direction-{key[4:]}.bin'
    data=bytearray(struct.pack('<4siif',b'CD01',depth,len(lines)-1,float(bias)))
    for s in lines[1:]:
        fields=s.split()
        for k in range(depth):
            d,t,z=fields[3*k:3*k+3]
            data.extend(struct.pack('<if',int(d),float(z)))
        data.extend(np.asarray(fields[3*depth:],dtype='<f4').tobytes())
    if file.exists():assert file.read_bytes()==data
    else:file.write_bytes(data)
    assert signature(features)==proof['data']['check']['inputs']['features']
    raw=np.memmap(features,dtype='<f2',mode='r').reshape(-1,5,D)
    labels=np.fromfile(src/'y.bin',dtype='<i4').reshape(-1,6)
    hold=labels[:,-1]==2
    sites=labels[hold,1];ranks=labels[hold,2]
    test=np.stack([raw[sites,0],raw[sites,ranks]],axis=1).astype('<f4')
    rng=np.random.default_rng(30823952)
    idx=rng.choice(np.where(raw[:,0,224]==1)[0],8192,replace=False)
    sample=raw[idx,:2].astype('<f4')
    synthetic=rng.normal(0,1,(2048,2,D)).astype('<f4')
    tie=rng.integers(0,2048,(1024,2,D)).astype('<f4')/2048+1
    tiny=rng.uniform(-.0001,.0001,(1024,2,D)).astype('<f4')
    x=np.concatenate([test,sample,synthetic,tie,tiny])
    snapped=x.astype('<f2').astype('<f4')
    cuts=np.fromfile(src/'cuts.bin',dtype='<f4').reshape(3*D,B)
    codes=np.empty((3*D,len(x)),dtype=np.uint8)
    for j in range(3*D):
        codes[j]=np.searchsorted(cuts[j,1:int(cuts[j,0])+1],column(snapped,j),side='left')
    expected=np.memmap(src/'x.bin',dtype='u1',mode='r').reshape(3*D,-1)[:,hold]
    assert np.array_equal(expected,codes[:,:len(test)])
    ideal=predict(model,codes,cuts,info['round'])
    with tempfile.TemporaryDirectory(dir=report) as tmp:
        inp=Path(tmp)/'in.f32';out=Path(tmp)/'out.f32'
        x.tofile(inp)
        subprocess.run([exe,file,inp,out],check=True)
        real=np.fromfile(out,dtype='<f4').reshape(len(x),1+2*D)
    assert np.array_equal(snapped,real[:,1:].reshape(snapped.shape))
    error=float(np.max(np.abs(real[:,0]-ideal)))
    assert error<1e-5
    for cut in (.1,.2,.3,.35,.4,.45,.475,.5,.525,.55,.575,.6):
        edge=np.log(cut/(1-cut))
        assert np.array_equal(real[:,0]>edge,ideal>edge)
    summary=dict(model=key,rounds=len(lines)-1,depth=depth,sha=signature(file),exe=signature(exe),
                 check=len(test),extra=len(sample),synthetic=len(x)-len(test)-len(sample),n=len(x),
                 rounded=int(snapped.size),max_error=error,thresholds=12,changed=0)
    print(summary,flush=True)
    (report/'verify.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('src','features','report','exe'):p.add_argument(name,type=Path)
    a=p.parse_args()
    check(a.src,a.features,a.report,a.exe)
