"""Collect synthetic public states. Targets are written only after the episode."""
from pathlib import Path
import hashlib
import json
import struct
import subprocess
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
from joint_data import WORK, ROOT, HERE, R, BITS, paired, public, sha, rows, sys

DEST=WORK/'samples'
MANIFEST='9bffe2f02afaca6e212a7c643394a772b43552af9aaf0feeafcd90bdd5cbe154'


def sample(row):
    folder=WORK/'train'
    case=int(row['case'])
    trial=bool((case*17+case//3)%2)
    stock=7+R*trial
    seq=[]
    class Logged(paired.Board):
        def observe(self):
            s,ids=super().observe()
            if len(s.past)>=30 and s.kinds<=24 and len(s.tiles)<=60:
                seq.append((public(s,stock-sum(BITS[k] for k in self.used)),sum(self.cleared.values())//3))
            return s,ids
    with patch.object(paired,'Board',Logged):
        result=paired.run_one((case,row['group'],folder/(row['case']+'.txt'),row['sha256'],'plan',trial))
    path=DEST/(row['case']+'.bin')
    with path.open('xb') as f:
        for i,(a,clear) in enumerate(seq):
            future=(result['n']-result['left'])//3-clear
            f.write(struct.pack('<hhhh',len(a),result['win'],future,result['left']//3))
            f.write(a.tobytes())
    return result['win'],len(seq),sha(path)


if __name__=='__main__':
    assert sys.platform=='win32' and __debug__
    assert sha(WORK/'train/manifest.csv')==MANIFEST and sha(paired.EXE)==paired.MODEL
    DEST.mkdir(exist_ok=True)
    assert not any(DEST.iterdir())
    paths=[Path(__file__),HERE/'joint_data.py',Path(paired.__file__),ROOT/'verification/items/table.py',ROOT/'plan48/inventory.py']
    meta=dict(head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
              source={p.name:sha(p) for p in paths},program=paired.MODEL,manifest=MANIFEST,
              sims=paired.SIMS,jobs=16,threads=1,millis=0,policy=paired.plan48.LOCK,python=sys.version.split()[0])
    total=wins=0
    digest=hashlib.sha256()
    with ProcessPoolExecutor(16,initializer=paired.initialize) as pool:
        for i,(w,n,h) in enumerate(pool.map(sample,rows(WORK/'train')),1):
            total+=n
            wins+=w
            digest.update(bytes.fromhex(h))
            if i%200==0:print(i,total,flush=True)
    assert all(meta['source'][p.name]==sha(p) for p in paths)
    meta.update(samples=total,wins=wins,digest=digest.hexdigest())
    (DEST/'meta.json').write_text(json.dumps(meta,indent=2)+'\n',newline='\n')
    print(meta)
