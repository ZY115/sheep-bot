"""Recompute move-order features and verify that all earlier inputs stay identical."""
from present import (ROOT,WORK,HERE,sha,sha256,Path,sys,json,plan48,JOBS,subprocess,
                     DEST,PER,SHARDS,request,load_path,np,argparse)


def project(a):
    assert sys.platform=='win32' and __debug__
    assert 0<=a.start<a.end<=SHARDS and all(x.isalnum() for x in (a.base,a.out,a.binary))
    base=WORK/a.base
    old=json.loads((base/'settings.json').read_text())
    assert old['width']==448 and old['jobs']==JOBS and old['worlds']==4
    src=WORK/old['source']
    setup=old['requests']
    assert setup==json.loads((src/'settings.json').read_text())
    walks=WORK/setup['src']
    assert sha(walks/'settings.json')==old['inventory']
    net=load_path(old['face'])
    assert sha(net)==old['posterior']
    exe=WORK/(a.binary+'.exe')
    info=json.loads(exe.with_suffix('.json').read_text())
    assert sha(exe)==info['program'] and info['target']=='windowmap'
    pin=DEST/f'index{SHARDS}.json'
    assert sha(pin)=='3c6b4c14591f7d9da80ad6e281df8b0135f55a6c6375fcbd82e87f62f990cab7'
    index=json.loads(pin.read_text())
    for k in range(a.start,a.end):assert sha(DEST/f'{k}.deals')==index['parts'][k][1]
    dst=WORK/a.out;dst.mkdir(exist_ok=True)
    cfg=dict(old,width=640,binary=info,wrapper=sha(Path(__file__)),parent=sha(base/'settings.json'),
             check=sha(HERE/'present.py'))
    spec=dst/'settings.json'
    if spec.exists():assert json.loads(spec.read_text())==cfg
    else:spec.write_text(json.dumps(cfg,sort_keys=True,indent=2)+'\n',newline='\n')
    cmd=dst/f'input{a.start}-{a.end}.bin'
    files=[dst/f'{i}.bin' for i in range(a.start*PER,a.end*PER,16)]
    assert not any(p.exists() or p.with_suffix('.pending').exists() for p in files)
    assert all((base/p.name).exists() for p in files)
    keys=np.concatenate([request(src,k,setup['trials'])for k in range(a.start,a.end)])
    with cmd.open('xb')as f:keys.tofile(f)
    subprocess.run([exe,DEST,dst,str(a.start),str(a.end),str(PER),str(JOBS),walks,cmd,net,str(old['paths'])],
                   check=True,env=plan48.environment(plan48.parameters()))
    cursor=valid=0;h=sha256()
    compared=same=ordered=0
    for p in files:
        raw=p.read_bytes();h.update(sha256(raw).digest())
        b=np.frombuffer(raw,'<i4').reshape(-1,326)
        classic=np.fromfile(base/p.name,'<i4').reshape(-1,230)
        assert np.array_equal(b[:,:230],classic),p
        assert np.array_equal(b[:,:4],keys[cursor:cursor+len(b)])
        x=b[:,6:].view('<f2')
        assert np.isfinite(x).all()
        taps=(b[:,4]>=-24)&(b[:,4]<1000)&(x[:,512]>0)
        compared+=int(taps.sum())
        same+=int((taps&(x[:,514]>0)).sum())
        ordered+=int((taps&(x[:,515]!=0)).sum())
        valid+=int(b[:,5].sum());cursor+=len(b)
    assert cursor==len(keys)
    record=dict(args=vars(a),requested=len(keys),valid=valid,query=sha(cmd),encoded=h.hexdigest(),
                compared=compared,same=same,gap=ordered)
    cmd.with_suffix('.json').write_text(json.dumps(record,sort_keys=True,indent=2)+'\n',newline='\n')
    print('verified',record,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('base')
    p.add_argument('out')
    p.add_argument('start',type=int)
    p.add_argument('end',type=int)
    p.add_argument('--binary',default='windowmap1')
    project(p.parse_args())
