"""Expose only the action and the public projection to the CPU feature encoder."""
from foundation import ROOT,WORK,HERE,sha,sha256,Path,sys,json,plan48,JOBS,subprocess
from predict import load_path
from growth import DEST,PER,SHARDS
import numpy as np
import argparse


def request(folder,k,replicas):
    path=folder/f'{k}.npy'
    meta=json.loads(path.with_suffix('.json').read_text())
    assert meta['digest']==sha(path)
    raw=np.load(path,allow_pickle=False)
    assert raw.dtype==np.int32 and raw.shape==(meta['trials'],22)
    x=raw.reshape(-1,replicas,22)
    assert (x[:,:,:4]==x[:,0:1,:4]).all() and (x[:,:,4]==np.arange(replicas)).all()
    assert x[:,0,0].min()>=k*PER and x[:,0,0].max()<(k+1)*PER
    return np.ascontiguousarray(x[:,0,:4])


def run(a):
    assert sys.platform=='win32' and __debug__
    assert 0<=a.start<a.end<=SHARDS and all(n.isalnum()for n in (a.src,a.out,a.binary,a.face))
    src=WORK/a.src;dest=WORK/a.out;dest.mkdir(exist_ok=True)
    setup=json.loads((src/'settings.json').read_text())
    walks=WORK/setup['src']
    net=load_path(a.face)
    assert sha(net)==json.loads((net.parent/'fit.json').read_text())['weights']
    exe=WORK/(a.binary+'.exe');binary=json.loads(exe.with_suffix('.json').read_text())
    assert sha(exe)==binary['program'] and binary['target']=='map_forks'
    pin=DEST/f'index{SHARDS}.json'
    assert sha(pin)=='3c6b4c14591f7d9da80ad6e281df8b0135f55a6c6375fcbd82e87f62f990cab7'
    entries=json.loads(pin.read_text())
    for i in range(a.start,a.end):assert sha(DEST/f'{i}.deals')==entries['parts'][i][1]
    cfg=dict(requests=setup,source=a.src,inventory=sha(walks/'settings.json'),wrapper=sha(Path(__file__)),
             binary=binary,face=a.face,posterior=sha(net),paths=a.paths,worlds=4,width=448,threads=1,jobs=JOBS)
    mark=dest/'settings.json'
    if mark.exists():assert json.loads(mark.read_text())==cfg
    else:mark.write_text(json.dumps(cfg,sort_keys=True,indent=2)+'\n',newline='\n')
    cmd=dest/f'input{a.start}-{a.end}.bin'
    ledger=cmd.with_suffix('.json')
    files=[dest/f'{i}.bin'for i in range(a.start*PER,a.end*PER,16)]
    assert not any(p.exists() or p.with_suffix('.pending').exists() for p in files)
    keys=np.concatenate([request(src,k,setup['trials'])for k in range(a.start,a.end)])
    with cmd.open('xb')as f:keys.tofile(f)
    subprocess.run([exe,DEST,dest,str(a.start),str(a.end),str(PER),str(JOBS),walks,cmd,net,str(a.paths)],
                   check=True,env=plan48.environment(plan48.parameters()))
    cursor=valid=0;h=sha256()
    for p in files:
        raw=p.read_bytes();h.update(sha256(raw).digest())
        b=np.frombuffer(raw,'<i4').reshape(-1,230)
        assert np.array_equal(b[:,:4],keys[cursor:cursor+len(b)])
        valid+=int(b[:,5].sum());cursor+=len(b)
    assert cursor==len(keys)
    record=dict(args=vars(a),requested=len(keys),valid=valid,query=sha(cmd),encoded=h.hexdigest())
    ledger.write_text(json.dumps(record,sort_keys=True,indent=2)+'\n',newline='\n')
    print('complete',record,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('src')
    p.add_argument('out')
    p.add_argument('start',type=int)
    p.add_argument('end',type=int)
    p.add_argument('--binary',default='forkmap1')
    p.add_argument('--face',default='face12')
    p.add_argument('--paths',type=int,default=16)
    run(p.parse_args())
