"""Build disjoint, paired training labels. Synthetic decks only. Never read a confirmation set."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import struct
from foundation import WORK,ROOT,HERE,rows,sha,sha256,sys,subprocess,plan48,json,Path

MANIFEST='e4e3154d40042bb42a7d65ff3a346ed0bb057750da7ca66fcbf871598bd9695e'
TRAIN=WORK/'train'
PACK=WORK/'train.deals'


def pack():
    assert sha(TRAIN/'manifest.csv')==MANIFEST
    def one(row):
        b=(TRAIN/(row['case']+'.txt')).read_bytes()
        assert sha256(b).hexdigest()==row['sha256']
        return struct.pack('<i',len(b))+b
    with ThreadPoolExecutor(16) as pool,PACK.open('xb') as f:
        for i,s in enumerate(pool.map(one,rows(TRAIN)),1):
            f.write(s)
    assert i==19200
    print('deals',i,sha(PACK),flush=True)
    PACK.with_suffix('.sha256').write_text(sha(PACK)+'\n',newline='\n')


def run(a):
    dest=WORK/a.output
    assert a.label.isalnum() and a.output.isalnum() and 0<=a.start<a.end<=19200
    assert a.start%16==0 and a.end%16==0 and sha(TRAIN/'manifest.csv')==MANIFEST
    assert sha(PACK)==PACK.with_suffix('.sha256').read_text().strip()
    exe=WORK/(a.label+'.exe')
    desc=json.loads(exe.with_suffix('.json').read_text())
    assert desc['program']==sha(exe) and desc['target']=='trainroll'
    dest.mkdir()
    meta=dict(program=desc,manifest=MANIFEST,body=sha(PACK),args=vars(a),jobs=16,threads=1,
              comparator=plan48.LOCK,wrapper=sha(Path(__file__)),python=sys.version.split()[0])
    (dest/'settings.json').write_text(json.dumps(meta,indent=2,sort_keys=True)+'\n',newline='\n')
    subprocess.run([exe,PACK,dest,str(a.start),str(a.end),'16'],check=True,
                   env=plan48.environment(plan48.parameters()))
    h=sha256()
    for i in range(a.start,a.end,16):h.update(bytes.fromhex(sha(dest/(str(i)+'.bin'))))
    (dest/'complete.sha256').write_text(h.hexdigest()+'\n',newline='\n')
    print('rollouts complete',h.hexdigest(),flush=True)


if __name__=='__main__':
    assert sys.platform=='win32' and __debug__
    p=argparse.ArgumentParser()
    p.add_argument('label')
    p.add_argument('output',nargs='?')
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--end',type=int,default=19200)
    cfg=p.parse_args()
    if cfg.label=='pack':pack()
    else:run(cfg)
