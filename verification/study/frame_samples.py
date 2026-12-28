"""Recover the frozen synthetic phone histories, then compare isolated choices.

The untouched first pass is required. The second pass records stdin only after
each controller exits, and must exactly reproduce its original row and path.
Only local, compressed *.local files contain inputs, responses or selected
indices. The independent evaluator runs later in a separate process.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import gzip
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import noisy_trial as trial
from pixel_audit import parse
from record import sha,BASE

DIGEST='ccac60730e6cf1babf7a25439205de0d6e5463ddfcc6511814ecb60caa4fdfee'
ORDER=('stock','selected')
ROOT=Path(__file__).resolve().parent


def save(path,value):
    body=json.dumps(value,ensure_ascii=True,separators=(',',':')).encode()
    tmp=path.with_suffix('.part')
    tmp.write_bytes(gzip.compress(body,compresslevel=4,mtime=0))
    tmp.rename(path)


def load(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def selected(records):
    # Last effective query at each accepted count. The public history
    # retains the order chosen by the screen recognizer.
    latest={}
    for j,(query,_) in enumerate(records):
        step,tiles=parse(query)
        latest[step]=(j,query,tiles)
    wanted={}
    for step,(j,query,tiles) in sorted(latest.items()):
        if not 30<=step<240:continue
        bright=sum(t[-1]for t in tiles)
        parts=query.splitlines()
        tag,size,*xs=parts[1].split()
        count=int(size)
        assert tag=='bar'and count==len(xs)
        if not 2<=count<=5 or bright<2:continue
        stratum=(step//30,'high'if count==5 else 'medium')
        if stratum in wanted:continue
        header=list(map(int,parts[0].split()))
        assert len(header)==12 and header[1:4]==[0,0,0] and header[11]==0
        assert header[5:8]==[240,0,1] and header[10]==12
        header[8]=step+1
        parts[0]=' '.join(map(str,header))
        last=next(h for h,row in enumerate(parts)if row.startswith('mind '))
        assert last+1+int(parts[last].split()[1])==len(parts)
        request='\n'.join(parts[:last]+['mind 0'])
        wanted[stratum]=dict(step=step,pressure=stratum[1],window=30*stratum[0],
                             index=j,visible=bright,tray=count,question=request,
                             digest=hashlib.sha256(request.encode()).hexdigest())
    return list(wanted.values())


def reproduce(job):
    i,arm,src,folder,meta,task,cfg,digest,out=job
    root=out/'repeat'
    captured=[]
    saved=trial.Session
    class Trace(saved):
        def __exit__(self,*args):
            status=super().__exit__(*args)
            captured.append(self.records)
            return status
    fn=Path(arm)/str(i)
    with TemporaryDirectory(dir=root)as tmp:
        dest=Path(tmp)
        (dest/arm).mkdir()
        trial.Session=Trace
        try:trial.play((i,meta,src),task,arm,dest,cfg,digest)
        finally:trial.Session=saved
        # Every scalar field and every physical action must match the original.
        for suffix in ('.json','.local'):
            file=fn.with_suffix(suffix)
            assert sha(folder/file)==sha(dest/file),(file,'original and replay differ')
    events,=captured
    assert len(events)==json.loads((folder/fn.with_suffix('.json')).read_bytes())['requests']
    wanted=selected(events)
    save(out/'inputs'/fn.with_suffix('.local'),
         dict(case=i,arm=arm,source=sha(folder/fn.with_suffix('.json')),queries=wanted))
    return len(wanted)


def ask(job):
    i,arm,src,folder,meta,task,cfg,digest,out=job
    fn=Path(arm)/str(i)
    data=load(out/'inputs'/fn.with_suffix('.local'))
    assert data['source']==sha(folder/fn.with_suffix('.json')) and (data['case'],data['arm'])==(i,arm)
    records=[]
    for q in data['queries']:
        entry=dict(digest=q['digest'])
        request=q['question']
        assert hashlib.sha256(request.encode()).hexdigest()==entry['digest']
        for policy in ORDER:
            opts={}if policy=='stock'else cfg['params']
            # No session reuse, warm start, model carry-over or retry.
            with trial.Session(BASE/cfg['route'],trial.solver.NET,opts)as pipe:
                reply=pipe.request(request,90)
            assert len(pipe.records)==1 and pipe.records[0][0]==request
            plans=[v.split()[1:]for v in reply.splitlines()if v.split()[:1]==['line']]
            if len(plans)>1:raise ValueError('Multiple plans')
            entry[policy]=dict(choice=int(plans[0][0])if plans and plans[0]else None,
                               plan=len(plans[0])if plans else 0,
                               answer=hashlib.sha256(reply.encode()).hexdigest())
        records.append(entry)
    save(out/'answers'/fn.with_suffix('.local'),records)
    return len(records)


def run(a):
    src,folder,cfg,n,items,plan,design=trial.verified(a.smoke,DIGEST)
    assert (folder/'summary.csv').exists()
    out=a.out
    out.mkdir(exist_ok=True)
    source=dict(digest=design,
                protocol=sha(ROOT/'SAMEFRAME.md'),program=sha(__file__),
                manifest=sha(src/'manifest.csv'),exe=sha(BASE/cfg['route']),
                summary=sha(folder/'summary.csv'),params=cfg['params'],
                inputs={p:sha(ROOT/p)for p in
                       ('pixel_audit.py','device.py','noisy_trial.py','phone_trial.py','prefix.py')},
                n=n,jobs=a.jobs)
    lock=out/'config.json'
    if not lock.exists()and a.action=='repeat':
        with lock.open('x',encoding='utf8')as f:json.dump(source,f,sort_keys=True,indent=2)
    assert json.loads(lock.read_bytes())==source
    code={'repeat':reproduce,'ask':ask}
    data={'repeat':'inputs','ask':'answers'}[a.action]
    if data=='answers':
        previous=json.loads((out/'repeat.json').read_bytes())
        observed=hashlib.sha256()
        for i in range(n):
            for arm in ORDER:observed.update(bytes.fromhex(sha(out/'inputs'/arm/f'{i}.local')))
        assert observed.hexdigest()==previous['digest']
    todo=[]
    for arm in ORDER:
        for tag in ('repeat',data):(out/tag/arm).mkdir(exist_ok=True,parents=True)
    for i in range(n):
        for arm in ORDER:
            if (out/data/arm/f'{i}.local').is_file():continue
            todo.append((i,arm,src,folder,items[i],plan[i],cfg,design,out))
    print('remaining histories',len(todo),flush=True)
    with ProcessPoolExecutor(a.jobs,initializer=trial.start)as pool:
        queue=[pool.submit(code[a.action],job)for job in todo]
        for j,task in enumerate(as_completed(queue),1):
            task.result()
            if j==1 or j%16==0 or j==len(todo):print(j,len(todo),flush=True)
    total=0
    hashes=hashlib.sha256()
    for i in range(n):
        for arm in ORDER:
            base=Path(arm)/f'{i}.local'
            file=out/data/base
            hashes.update(bytes.fromhex(sha(file)))
            stored=load(out/'inputs'/base)
            assert stored['source']==sha(folder/base.with_suffix('.json'))
            q=stored['queries']
            total+=len(q)
            if data=='answers':
                assert [r['digest']for r in load(file)]==[r['digest']for r in q]
    record=dict(action=a.action,n=n,selection=sha(lock),digest=hashes.hexdigest(),scenes=total)
    if data=='answers':
        baseline=json.loads((out/'repeat.json').read_bytes())
        assert baseline['scenes']==total and baseline['selection']==sha(lock)
        record['inputs']=baseline['digest']
    result=out/(a.action+'.json')
    if result.exists():assert json.loads(result.read_bytes())==record
    else:
        with result.open('x')as f:json.dump(record,f,sort_keys=True,indent=2)
    print(record,flush=True)


if __name__=='__main__':
    if not __debug__ or sys.platform!='win32':raise RuntimeError('Use Windows with assertions')
    cli=argparse.ArgumentParser()
    cli.add_argument('action',choices=['repeat','ask'])
    cli.add_argument('out',type=Path)
    cli.add_argument('--jobs',type=int,default=16)
    cli.add_argument('--smoke',action='store_true')
    args=cli.parse_args()
    if not 1<=args.jobs<=16:cli.error('jobs must be 1..16')
    run(args)
