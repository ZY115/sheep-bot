"""Paired hidden-state replicas or supervised next-face labels, training only."""
import argparse
from growth import DEST,FIRST,PER,SHARDS
from foundation import WORK,HERE,sha,sha256,sys,subprocess,plan48,JOBS,json,Path

def run(a):
    assert __debug__ and sys.platform=='win32' and a.label.isalnum() and a.output.isalnum()
    assert 0<=a.first<a.end<=SHARDS
    pin=DEST/f'index{SHARDS}.json'
    assert sha(pin)=='3c6b4c14591f7d9da80ad6e281df8b0135f55a6c6375fcbd82e87f62f990cab7'
    data=json.loads(pin.read_text())
    for i in range(a.first,a.end):assert sha(DEST/f'{i}.deals')==data['parts'][i][1]
    exe=WORK/(a.label+'.exe')
    settings=json.loads(exe.with_suffix('.json').read_text())
    assert settings['program']==sha(exe) and settings['target'] in ('draws','replica')
    width=1296 if settings['target']=='draws' else 1144
    folder=WORK/a.output
    folder.mkdir(exist_ok=True)
    info=dict(binary=settings,source=sha(pin),wrapper=sha(Path(__file__)),policy=plan48.LOCK,width=width,
              python=sys.version.split()[0],jobs=JOBS,threads=1,shard=PER)
    mark=folder/'settings.json'
    if mark.exists():assert json.loads(mark.read_text())==info
    else:mark.write_text(json.dumps(info,sort_keys=True,indent=2)+'\n',newline='\n')
    out=folder/f'batch{a.first}-{a.end}.json'
    assert not out.exists()
    parts=[folder/(str(i)+'.bin') for i in range(a.first*PER,a.end*PER,16)]
    assert not any(p.exists() or p.with_suffix('.pending').exists() for p in parts)
    subprocess.run([exe,DEST,folder,str(a.first),str(a.end),str(PER),str(JOBS)],check=True,
                   env=plan48.environment(plan48.parameters()))
    h=sha256();n=0
    for path in parts:
        body=path.read_bytes()
        assert len(body)%width==0
        n+=len(body)//width
        h.update(sha256(body).digest())
    report=dict(args=vars(a),count=n,digest=h.hexdigest())
    out.write_text(json.dumps(report,sort_keys=True,indent=2)+'\n',newline='\n')
    print('completed',n,'rows',report['digest'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('label')
    parser.add_argument('output')
    parser.add_argument('first',type=int)
    parser.add_argument('end',type=int)
    run(parser.parse_args())
