"""Additional training-only opening packs. Never grow or inspect a confirmation set."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import struct
import tempfile
from foundation import WORK,HERE,ROOT,SETS,LEVELS,GENERATOR,GROUPS,make_set,sha,sha256,rows,Path,sys,json,csv

DEST=WORK/'growth'
FIRST=1850000000
PER=1600
SHARDS=120


def pack(k):
    assert 0<=k<SHARDS
    body=DEST/f'{k}.deals'
    log=DEST/f'{k}.csv'
    if log.exists():
        assert sha(body)==(DEST/f'{k}.sha256').read_text().strip()
        return k
    assert not body.exists()
    with tempfile.TemporaryDirectory(dir=DEST) as tmp:
        folder=Path(tmp)
        make_set(folder,ROOT,FIRST+k*PER,PER//10,GROUPS,LEVELS)
        batch=rows(folder)
        with body.open('xb') as out:
            for j,r in enumerate(batch):
                content=(folder/(r['case']+'.txt')).read_bytes()
                assert j==int(r['case']) and sha256(content).hexdigest()==r['sha256']
                out.write(struct.pack('<i',len(content)))
                out.write(content)
            assert j==PER-1
        (DEST/f'{k}.sha256').write_text(sha(body)+'\n',newline='\n')
        with log.open('xb') as out:out.write((folder/'manifest.csv').read_bytes())
    return k


def verify(count):
    seeds=set();hashes=set()
    for name in ('study','joint','items','foresight'):
        for path in (ROOT/'out'/name).glob('*/manifest.csv'):
            for r in rows(path.parent):
                if 'seed' in r:seeds.add(r['seed'])
                if 'sha256' in r:hashes.add(r['sha256'])
    log=[]
    for k in range(count):
        body=DEST/f'{k}.deals'
        manifest=DEST/f'{k}.csv'
        with manifest.open(encoding='utf-8-sig') as f:batch=list(csv.DictReader(f))
        assert len(batch)==PER and {int(r['seed']) for r in batch}==set(range(FIRST+k*PER,FIRST+(k+1)*PER))
        with body.open('rb') as f:
            for j,r in enumerate(batch):
                assert j==int(r['case']) and r['seed'] not in seeds and r['sha256'] not in hashes
                seeds.add(r['seed']);hashes.add(r['sha256'])
                n,=struct.unpack('<i',f.read(4))
                assert sha256(f.read(n)).hexdigest()==r['sha256']
            assert not f.read()
        digest=sha(body)
        assert digest==(DEST/f'{k}.sha256').read_text().strip()
        log.append((k,digest,sha(manifest)))
    pin=dict(source=sha(Path(__file__)),generator=GENERATOR,maker=sha(Path(make_set.__code__.co_filename)),
             layout=sha(ROOT/'fakegame.py'),start=FIRST,shard=PER,count=count,parts=log)
    dst=DEST/f'index{count}.json'
    mark=json.dumps(pin,indent=2,sort_keys=True)+'\n'
    if dst.exists():assert dst.read_text()==mark
    else:dst.write_text(mark,newline='\n')
    print('verified',count*PER,sha(dst),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--count',type=int,default=SHARDS)
    p.add_argument('--jobs',type=int,default=4)
    p.add_argument('--verify',action='store_true')
    opt=p.parse_args()
    assert __debug__ and sys.platform=='win32' and sha(LEVELS)==GENERATOR
    assert 0<opt.count<=SHARDS and 0<opt.jobs<=16 and len(GROUPS)==10
    DEST.mkdir(exist_ok=True)
    if not opt.verify:
        with ProcessPoolExecutor(opt.jobs) as pool:
            for i in pool.map(pack,range(opt.count)):
                if i%4==3 or i==0:print('created',(i+1)*PER,flush=True)
    verify(opt.count)
