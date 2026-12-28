"""Pinned, shard-addressable comparison jobs, 16 games at a time."""
import argparse
from growth import DEST,PER,SHARDS,FIRST
from foundation import WORK,HERE,ROOT,JOBS,sha,sha256,sys,subprocess,plan48,json,Path

def verify(dest,first,last):
    h=sha256()
    rows=0
    for i in range(first*PER,last*PER,16):
        p=dest/(str(i)+'.bin')
        assert p.is_file() and not p.stat().st_size%1144
        rows+=p.stat().st_size//1144
        h.update(bytes.fromhex(sha(p)))
    return dict(first=first,last=last,examples=rows,digest=h.hexdigest())


def run(a):
    assert __debug__ and sys.platform=='win32' and a.binary.isalnum() and a.out.isalnum()
    assert 0<=a.first<a.last<=a.index<=SHARDS
    pin=DEST/f'index{a.index}.json'
    info=json.loads(pin.read_text())
    assert info['start']==FIRST and info['shard']==PER and info['count']==a.index
    for k in range(a.first,a.last):
        assert sha(DEST/f'{k}.deals')==info['parts'][k][1]
    dest=WORK/a.out
    exe=WORK/(a.binary+'.exe')
    code=json.loads(exe.with_suffix('.json').read_text())
    assert code['program']==sha(exe) and code['target']=='grow'
    dest.mkdir(exist_ok=True)
    settings=dict(binary=code,plan=plan48.LOCK,wrapper=sha(Path(__file__)),jobs=JOBS,threads=1,
                  python=sys.version.split()[0],worlds=8,horizon=12,public=sha(HERE/'mentor.hpp'))
    mark=dest/'settings.json'
    if mark.exists():assert json.loads(mark.read_text())==settings
    else:mark.write_text(json.dumps(settings,sort_keys=True,indent=2)+'\n',newline='\n')
    record=dest/f'batch{a.first}-{a.last}.json'
    assert not record.exists()
    if not a.verify:
        for i in range(a.first*PER,a.last*PER,16):
            assert not (dest/(str(i)+'.bin')).exists() and not (dest/(str(i)+'.pending')).exists()
        subprocess.run([exe,DEST,dest,str(a.first),str(a.last),str(PER),str(JOBS)],check=True,
                        env=plan48.environment(plan48.parameters()))
    summary=verify(dest,a.first,a.last)
    summary.update(args=vars(a),manifest=sha(pin))
    record.write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n',newline='\n')
    print('complete',summary['examples'],summary['digest'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('binary')
    p.add_argument('out')
    p.add_argument('first',type=int)
    p.add_argument('last',type=int)
    p.add_argument('--index',type=int,default=SHARDS)
    p.add_argument('--verify',action='store_true')
    run(p.parse_args())
