"""Adjudicate already committed same-screen decisions without loading a model.

Synthetic deals and move IDs stay in out/. This independent pass checks that
the bright faces are identifiable by a unique translation, that histories
agree, and that every returned win has a legal physical action sequence.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,as_completed
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

from compare_phone import Audit
from record import BASE,rows,indexed,sha,write
from frame_report import scores

ARMS=('stock','selected')


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def position(query,deck,audit,moves):
    step=query['step']
    if step>len(moves):return None,'short'
    line=iter(query['question'].splitlines())
    settings=tuple(map(int,next(line).split()))
    assert settings[8]==step+1 and settings[5:8]==(240,0,1)
    def fields(key):
        tag,*values=next(line).split()
        assert tag==key
        return list(map(int,values))
    def many(tag):
        count,=fields(tag)
        return [tuple(map(int,next(line).split())) for _ in range(count)]
    n,*tray=fields('bar')
    cleared=fields('cleared')
    assert n==len(tray)==query['tray'] and not any(fields('out'))
    tiles=many('tiles')
    history=many('past')
    assert len(history)==step
    before=moves[:step]
    removed=sum(1<<i for i in before)
    remaining=audit.start^removed
    locations=[j for j in range(len(deck)) if remaining>>j&1 and not remaining&audit.parents[j]]
    actual={tuple(deck[j][:2]):j for j in locations}
    bright={i:(x,y,k)for i,(x,y,z,k,pile,lit)in enumerate(tiles)if lit}
    assert len(bright)==query['visible']
    if len(actual)!=len(locations)or len(actual)!=len(bright):return None,'count'
    dx=min(x for x,y in actual)-min(x for x,y,k in bright.values())
    dy=min(y for x,y in actual)-min(y for x,y,k in bright.values())
    observed={(x+dx,y+dy):i for i,(x,y,k) in bright.items()}
    if actual.keys()!=observed.keys():return None,'locations'
    if Counter(tuple(deck[j][:2])for j in before)!=Counter((x+dx,y+dy)for x,y,z,k in history):
        return None,'history'
    labels,ids={},{}
    for pos,i in observed.items():
        j=actual[pos]
        ids[i]=j
        t,k=deck[j][3],bright[i][2]
        if k<0 or labels.setdefault(k,t)!=t:return None,'faces'
    if len(set(labels.values()))!=len(labels):return None,'faces'
    count=Counter(deck[i][3]for i in before)
    past=Counter(k for _,_,_,k in history)
    current=Counter(tray)
    if sum(c%3 for c in count.values())!=n:return None,'tray'
    if any(k<0 or k>=settings[0]for k in set(past)|set(current)|set(labels)):
        return None,'unknown'
    if any(cleared[k]+current[k]!=past[k]for k in range(settings[0])):
        return None,'accounting'
    if sorted(count.values())!=sorted(past.values()):
        return None,'frequencies'
    if any(past[k]!=count[t] or current[k]!=count[t]%3 for k,t in labels.items()):
        return None,'labels'
    return ids,'ok'


def evaluate(args):
    i,arm,a,data,out,prior,src,folder,exe=args
    path=Path(arm)/f'{i}.local'
    check=src/f'{i}.txt'
    assert sha(check)==data['sha256']
    deck=[tuple(map(int,line.split()))for line in check.read_text().splitlines()]
    audit=Audit(check)
    moves=json.loads((folder/path).read_bytes())
    original=json.loads((folder/path.with_suffix('.json')).read_bytes())
    assert sha(folder/path)==original['path']
    if not original['overflow']:
        assert audit.scan(moves)==(len(deck)-len(moves),original['bar'],original['legal'])
    qs=read(a.sample/'inputs'/path)
    results=read(a.sample/'answers'/path)
    assert qs['source']==sha(folder/path.with_suffix('.json')) and qs['arm']==arm and qs['case']==i
    assert len(qs['queries'])==len(results)
    records=[]
    tasks=[]
    for j,(query,pair) in enumerate(zip(qs['queries'],results)):
        assert pair['digest']==query['digest']==hashlib.sha256(query['question'].encode()).hexdigest()
        record={k:query[k]for k in ('index','step','window','pressure','tray','visible','digest')}
        record.update(case=i,arm=arm,group=data['group'],condition=original['condition'])
        ids,why=position(query,deck,audit,moves)
        if original['overflow']or not original['synchronized']:ids,why=None,'synchronization'
        decisions=[pair[key]['choice']for key in ARMS]
        if ids and not all(v in ids for v in decisions):ids,why=None,'choice'
        same=bool(ids and decisions[0]==decisions[1])
        record.update(mapping=why,equal=int(same))
        key=(i,arm,query['step'])
        old=prior.get(key)
        if old:assert all(str(v)==old[k]for k,v in record.items())
        for side in ARMS:
            record[side]=int(old[side])if old else -1
            record[side+'_nodes']=int(old[side+'_nodes'])if old else 0
        if ids and not same:
            # Alternate the order of two competing proof searches.
            for idx in ([1,0]if (j+i)%2 else [0,1]):
                tag=ARMS[idx]
                if record[tag]==-1 or a.recheck and record[tag]==0:
                    tasks.append((j,tag,query['step'],ids[decisions[idx]]))
        records.append(record)
    if tasks:
        lines=[f'{len(moves)} {len(tasks)}',' '.join(map(str,moves))]
        lines+=['%d %d'%(after,move) for _,_,after,move in tasks]
        inp=('\n'.join(lines)+'\n').encode()
        completed=subprocess.run([exe,check,str(a.nodes),str(a.beam),str(int(a.plain))],
                                 input=inp,stdout=subprocess.PIPE,check=True)
        proofs=completed.stdout.splitlines()
        assert len(proofs)==len(tasks)
        for (j,key,step,move),proof in zip(tasks,proofs):
            status,nodes,*tail=map(int,proof.split())
            assert nodes>=0 and status in (-1,0,1)
            rec=records[j]
            rec[key+'_nodes']+=nodes
            if status==1:
                path_ids=moves[:step]+[move]+tail
                assert audit.scan(path_ids)==(0,0,0)
            else:assert not tail
            if rec[key]>=0:
                assert rec[key]==0 and status==0,'negative result did not replicate'
            else:rec[key]=status
        proof_file=out/'proofs'/path
        with proof_file.open('xb')as f:f.write(gzip.compress(inp+b'\n'+completed.stdout,mtime=0))
    return records

def main(a):
    cfg=json.loads((a.sample/'config.json').read_bytes())
    n=cfg['n']
    if cfg['digest']=='smoke':
        src,folder=BASE/'dev',BASE/'shifts-smoke'
        assert n==8
    else:
        src,folder=BASE/'shifts480',BASE/'phone480'
        assert n==480 and cfg['digest']==sha(folder/'noise-design.json')
    assert sha(folder/'summary.csv')==cfg['summary'] and sha(src/'manifest.csv')==cfg['manifest']
    assert cfg['protocol']==sha(Path(__file__).with_name('SAMEFRAME.md'))
    manifest=indexed(src/'manifest.csv')
    digests={}
    for tag,stage in (('inputs','repeat'),('answers','ask')):
        record=json.loads((a.sample/(stage+'.json')).read_bytes())
        assert record['n']==n and record['selection']==sha(a.sample/'config.json')
        root=hashlib.sha256()
        for i in range(n):
            for arm in ARMS:
                root.update(bytes.fromhex(sha(a.sample/tag/arm/f'{i}.local')))
        digests[tag]=root.hexdigest()
        assert digests[tag]==record['digest']
    assert digests['inputs']==record['inputs']
    previous={}
    if a.extend:
        earlier=json.loads((a.extend/'proof.json').read_bytes())
        assert earlier['digests']==digests and earlier['n']==n
        assert earlier['results']==sha(a.extend/'frames.csv')
        previous={(int(r['case']),r['arm'],int(r['step'])):r for r in rows(a.extend/'frames.csv')}
        assert len(previous)==record['scenes']
    if a.recheck:assert a.extend and a.plain
    a.out.mkdir()
    for arm in ARMS:(a.out/'proofs'/arm).mkdir(parents=True)
    todo=[(i,arm,a,manifest[i],a.out,previous,src,folder,a.exe)for i in range(n)for arm in ARMS]
    results=[]
    with ThreadPoolExecutor(a.jobs)as pool:
        queue=[pool.submit(evaluate,v)for v in todo]
        for j,task in enumerate(as_completed(queue),1):
            results.extend(task.result())
            if j%32==0 or j==len(todo):print(j,len(todo),flush=True)
    assert len(results)==record['scenes']
    results.sort(key=lambda r:(r['case'],r['arm'],r['step']))
    write(a.out/'frames.csv',results)
    table=scores(results,n)
    write(a.out/'effects.csv',table)
    metadata=dict(nodes=a.nodes,beam=a.beam,plain=a.plain,recheck=a.recheck,jobs=a.jobs,n=n,
                  prior=sha(a.extend/'proof.json')if a.extend else None,digests=digests,
                  configuration=sha(a.sample/'config.json'),exe=sha(a.exe),
                  sources={s:sha(Path(__file__).with_name(s))for s in
                           ('certificate.hpp','exchange.hpp','frame_report.py','frame_proof.py',
                            'compare_phone.py','frame_certify.cpp','SAMEFRAME.md')},
                  results=sha(a.out/'frames.csv'),effects=sha(a.out/'effects.csv'))
    with (a.out/'proof.json').open('x')as f:json.dump(metadata,f,sort_keys=True,indent=2)
    print(Counter(v['mapping']for v in results),table[0],flush=True)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Use assertions')
    cli=argparse.ArgumentParser()
    cli.add_argument('sample',type=Path)
    cli.add_argument('out',type=Path)
    cli.add_argument('--extend',type=Path)
    cli.add_argument('--plain',action='store_true')
    cli.add_argument('--recheck',action='store_true')
    cli.add_argument('--nodes',type=int,default=8000)
    cli.add_argument('--beam',type=int,default=48)
    cli.add_argument('--jobs',type=int,default=16)
    cli.add_argument('--exe',type=Path,default=BASE/'frame-certify.exe')
    args=cli.parse_args()
    if not (0<args.jobs<=16 and args.nodes>0 and args.beam>=0):cli.error('check resource limits')
    main(args)
