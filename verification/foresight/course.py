"""Windows-only training trajectory packs. Decks remain inside the training judge."""
from foundation import HERE,WORK,sha,sha256,sys,Path,subprocess,json,JOBS,plan48
from growth import DEST,PER,SHARDS
import numpy as np
import argparse

N=352
DECK=1776
FRAME=224


def data(blob,begin):
    p=0
    for j in range(begin,begin+16):
        header=np.frombuffer(blob,'<i4',4,p)
        index,n,steps,left=map(int,header)
        assert index==j and 0<n<=N and 1<=steps<=n+22 and 0<=left<=n and left%3==0
        deck=np.frombuffer(blob,'<i4',DECK//4,p);p+=DECK
        traces=np.frombuffer(blob,'<i4',steps*(FRAME//4),p).reshape(steps,-1);p+=steps*FRAME
        assert (traces[:,0]==index).all() and (traces[:,1]==np.arange(steps)).all()
        assert (traces[:,-6:].copy().view('u1')%3==0).all()
        yield deck,traces
    assert p==len(blob)


def group(path,first,end):
    folder=WORK/path
    decks=[];frames=[]
    for i in range(first,end,16):
        b=(folder/f'{i}.bin').read_bytes()
        for d,f in data(b,i):
            decks.append(d);frames.append(f)
    return np.stack(decks),np.concatenate(frames)


def run(a):
    assert __debug__ and sys.platform=='win32' and a.binary.isalnum() and a.dest.isalnum()
    assert 0<=a.first<a.end<=SHARDS
    pin=DEST/f'index{SHARDS}.json'
    assert sha(pin)=='3c6b4c14591f7d9da80ad6e281df8b0135f55a6c6375fcbd82e87f62f990cab7'
    inputs=json.loads(pin.read_text())
    for i in range(a.first,a.end):assert sha(DEST/f'{i}.deals')==inputs['parts'][i][1]
    exe=WORK/(a.binary+'.exe')
    binary=json.loads(exe.with_suffix('.json').read_text())
    assert binary['target']=='record' and sha(exe)==binary['program']
    dest=WORK/a.dest;dest.mkdir(exist_ok=True)
    details=dict(binary=binary,source=sha(pin),teacher=plan48.LOCK,wrapper=sha(Path(__file__)),
                 jobs=JOBS,threads=1,per=PER,frame=FRAME,deck=DECK)
    mark=dest/'settings.json'
    if mark.exists():assert json.loads(mark.read_text())==details
    else:mark.write_text(json.dumps(details,sort_keys=True,indent=2)+'\n',newline='\n')
    report=dest/f'batch{a.first}-{a.end}.json'
    assert not report.exists()
    files=[dest/f'{i}.bin'for i in range(a.first*PER,a.end*PER,16)]
    assert not any(p.exists()or p.with_suffix('.pending').exists()for p in files)
    subprocess.run([exe,DEST,dest,str(a.first),str(a.end),str(PER),str(JOBS)],check=True,
                   env=plan48.environment(plan48.parameters()))
    h=sha256();steps=deals=wins=0
    for path in files:
        b=path.read_bytes()
        h.update(sha256(b).digest())
        for d,f in data(b,int(path.stem)):
            steps+=len(f);deals+=1;wins+=int(not d[3])
    record=dict(args=vars(a),steps=steps,games=deals,wins=wins,digest=h.hexdigest())
    report.write_text(json.dumps(record,sort_keys=True,indent=2)+'\n',newline='\n')
    print('complete',record,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('binary')
    p.add_argument('dest')
    p.add_argument('first',type=int)
    p.add_argument('end',type=int)
    run(p.parse_args())
