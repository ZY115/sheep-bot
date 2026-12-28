"""Replay slate requests with both the public reference policy and a learned actor."""
from present import (ROOT,WORK,HERE,sha,sha256,Path,sys,json,plan48,JOBS,subprocess,
                     DEST,PER,SHARDS,request,load_path,np,argparse)


def project(a):
    assert sys.platform=='win32' and __debug__
    assert 0<=a.start<a.end<=SHARDS and all(x.isalnum() for x in (a.source,a.actor,a.out,a.binary))
    src=WORK/a.source
    setup=json.loads((src/'settings.json').read_text())
    walks=WORK/setup['src']
    if a.compare:
        assert a.compare.isalnum()
        ref=WORK/a.compare
        older=json.loads((ref/'settings.json').read_text())
        assert older['requests']==setup and older['width']==448 and older['worlds']==4
    actor=load_path(a.actor)
    fit=json.loads((actor.parent/'fit.json').read_text())
    assert sha(actor)==fit['export'] and fit['args']['width']==128
    width=fit.get('width_input',128)
    exe=WORK/(a.binary+'.exe')
    info=json.loads(exe.with_suffix('.json').read_text())
    assert sha(exe)==info['program'] and info['target']=={128:'relaymap',256:'relayplus'}[width]
    pin=DEST/f'index{SHARDS}.json'
    assert sha(pin)=='3c6b4c14591f7d9da80ad6e281df8b0135f55a6c6375fcbd82e87f62f990cab7'
    index=json.loads(pin.read_text())
    for k in range(a.start,a.end):assert sha(DEST/f'{k}.deals')==index['parts'][k][1]
    dst=WORK/a.out;dst.mkdir(exist_ok=True)
    cfg=dict(requests=setup,source=a.source,inventory=sha(walks/'settings.json'),wrapper=sha(Path(__file__)),
             binary=info,actor=a.actor,actor_width=width,posterior=sha(actor),paths=0,worlds=4,width=448,
             check=sha(HERE/'present.py'),jobs=JOBS,threads=1)
    spec=dst/'settings.json'
    if spec.exists():assert json.loads(spec.read_text())==cfg
    else:spec.write_text(json.dumps(cfg,sort_keys=True,indent=2)+'\n',newline='\n')
    cmd=dst/f'input{a.start}-{a.end}.bin'
    files=[dst/f'{i}.bin' for i in range(a.start*PER,a.end*PER,16)]
    assert not any(p.exists() or p.with_suffix('.pending').exists() for p in files)
    keys=np.concatenate([request(src,k,setup['trials'])for k in range(a.start,a.end)])
    with cmd.open('xb')as f:keys.tofile(f)
    subprocess.run([exe,DEST,dst,str(a.start),str(a.end),str(PER),str(JOBS),walks,cmd,actor,'0'],
                   check=True,env=plan48.environment(plan48.parameters()))
    cursor=valid=0;h=sha256()
    active=chose=0
    for p in files:
        raw=p.read_bytes();h.update(sha256(raw).digest())
        b=np.frombuffer(raw,'<i4').reshape(-1,230)
        if a.compare:
            old=np.fromfile(ref/p.name,'<i4').reshape(-1,230)
            assert np.array_equal(b[:,:166],old[:,:166]),p
        assert np.array_equal(b[:,:4],keys[cursor:cursor+len(b)])
        x=b[:,6:].view('<f2')
        assert np.isfinite(x).all()
        assert (x[:,352]==b[:,5]).all(),p
        assert (x[:,356]>=0).all() and (x[:,356]<=1).all()
        active+=int(((b[:,5]==1)&(b[:,2]==0)).sum())
        chose+=int(((b[:,5]==1)&(b[:,2]==0)&(x[:,357]==1)).sum())
        valid+=int(b[:,5].sum());cursor+=len(b)
    assert cursor==len(keys)
    record=dict(args=vars(a),requested=len(keys),valid=valid,query=sha(cmd),encoded=h.hexdigest(),
                primary_sites=active,agreed=chose)
    cmd.with_suffix('.json').write_text(json.dumps(record,sort_keys=True,indent=2)+'\n',newline='\n')
    print('verified',record,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source')
    p.add_argument('out')
    p.add_argument('actor')
    p.add_argument('start',type=int)
    p.add_argument('end',type=int)
    p.add_argument('--binary',default='relaymap1')
    p.add_argument('--compare')
    project(p.parse_args())
