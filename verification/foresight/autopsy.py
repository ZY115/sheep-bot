"""Retrospective local alternatives in a synthetic pilot cohort.

Snapshots and all private information stay inside the evaluator. The player
only gets a normal observation. Replaying the incumbent continuation is
mandatory for each inspected prefix. A positive result is a witness for a
given continuation, a negative result is not an impossibility proof.
"""
from collections import Counter,deque
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from hashlib import sha256
import argparse
import csv
import json
from time import perf_counter
from types import SimpleNamespace
from foundation import paired,board,WORK,HERE,rows,JOBS,sha,solver,subprocess
from control import M,U,S,R,STOP,CODES,Action
import control
from match import apply_item

NAME='noGuard'
CFG=SimpleNamespace(mode='move5')
INCUMBENT='b5b9acb1c270c99e3d4e595a005f69643f7f956d9ed56d8eb4bb8e7a71cf577e'


def clone(b):
    q=copy(b)
    for k in ('colors','labels','active','partial','known','tray','past','cleared','used','path','mind'):
        setattr(q,k,copy(getattr(b,k)))
    q.aside=[col.copy() for col in b.aside]
    return q


def stock(b):return {U,S,M}-set(b.used)


def ask(b,child):
    s,ids=b.observe()
    available=stock(b)
    if control.proof(s,available):return s,ids,None,Action(STOP)
    a,base=control.proposal(s,available,list(b.used),b.steps,child,True)
    b.mind=a.mind
    chosen=control.choose(CFG,s,available,list(b.used),b.steps,a,base,Counter())
    return s,ids,a,chosen


def play(b,s,ids,a,chosen,*,single=False):
    if chosen.item:
        assert chosen.item in stock(b)
        apply_item(b,chosen.item)
    else:
        line=[chosen.pick] if single else control.safe_prefix(s,a.line)
        assert chosen.pick==line[0]
        for tile in line:
            if tile>=len(ids):break
            b.take(b.resolve(tile,ids))


def finish(b,child):
    while b.remaining():
        s,ids,a,chosen=ask(b,child)
        if chosen.item==STOP:break
        play(b,s,ids,a,chosen)
    b.check()
    return b.remaining()


def signature(b):return sha256(json.dumps(b.path).encode()).hexdigest()


def legal(s,available):
    if len(s.bar)>=3:
        for name in (M,S,U):
            if name in available and (name!=U or s.last>=0):yield Action(name)
    for i,t in enumerate(s.tiles):
        if t.lit and s.held!=i and (len(s.bar)<6 or s.bar.count(t.kind)==2):
            yield Action(None,i)
    for k,n in enumerate(s.out):
        if n and (len(s.bar)<6 or s.bar.count(k)==2):yield Action(None,-1-k)


def feature(s,action):
    if action.item:return CODES[action.item]
    i=action.pick
    k=s.tiles[i].kind if i>=0 else -1-i
    source='loose' if i<0 else 'pile' if s.tiles[i].pile>0 else 'board'
    return source+str(s.bar.count(k))


def history(b,child,limit):
    items=deque(maxlen=limit)
    while b.remaining():
        s,ids,a,act=ask(b,child)
        if act.item==STOP:break
        items.append((clone(b),s,ids,a,act))
        play(b,s,ids,a,act)
    b.check()
    return items

def investigate(arg):
    row,record,limit=arg
    b=board(row,'pilot')
    with paired.Process() as child:
        solver.warm(child)
        sites=history(b,child,limit)
        assert signature(b)==record['path'] and b.remaining()==int(record['left'])
        result=[]
        for gap,(q,s,ids,a,act) in enumerate(reversed(sites)):
            opts=list(legal(s,stock(q)))
            if act not in opts or len(opts)<2:continue
            anchor=clone(q)
            play(anchor,s,ids,a,act)
            assert finish(anchor,child)==b.remaining() and signature(anchor)==record['path'],(row['case'],gap)
            single=clone(q)
            play(single,s,ids,a,act,single=True)
            one=finish(single,child)
            for j,alt in enumerate(opts):
                if alt==act:continue
                branch=clone(q)
                play(branch,s,ids,a,alt,single=True)
                left=finish(branch,child)
                result.append(dict(case=row['case'],gap=gap,slots=len(s.bar),distance=b.steps-q.steps,
                           stock=''.join(x for x,k in zip('MUS',(M,U,S)) if k in stock(q)),
                           held=int(s.held>=0),old=feature(s,act),alt=feature(s,alt),ordinal=j,
                           normal=b.remaining(),single=one,other=left))
    return result


def summarize(data):
    cases={r['case'] for r in data}
    print('inspected',len(cases),'cases',len(data),'challengers',len({(r['case'],r['gap']) for r in data}),'decisions')
    for cutoff in (0,1,2,4,8,12,15,23,31,47,63,99):
        d=[r for r in data if int(r['gap'])<=cutoff]
        if not d:continue
        better=[r for r in d if int(r['other'])<min(int(r['normal']),int(r['single']))]
        win=[r for r in better if not int(r['other'])]
        def count(z):return len({r['case'] for r in z})
        print('last',cutoff+1,'better',count(better),'won',count(win),'win via card',
              count([r for r in win if len(r['alt'])>1]),'via item',count([r for r in win if len(r['alt'])==1]))
        if len(d)==len(data):break
    final=[r for r in data if int(r['gap'])==0]
    print('terminal choices',Counter(r['alt'] for r in final))
    print('last winning actions',Counter(r['alt'] for r in {
        i:next(r for r in win if r['case']==i) for i in {v['case'] for v in win}}.values()))


def run(opt):
    source=WORK/'trials'/NAME/'games.csv'
    assert sha(source)==INCUMBENT and opt.name.isalnum()
    with source.open() as f:
        selected=[r for r in csv.DictReader(f) if int(r['no_return'])>0]
    assert len(selected)==95 and all(r['win']=='0' for r in selected)
    allrows=rows(WORK/'pilot')
    batch=[(allrows[int(r['case'])],r,opt.sites) for r in selected[:opt.count]]
    out=WORK/opt.name
    out.mkdir()
    known=['autopsy.py','match.py','shield.py','control.py','shelf.py','foundation.py']
    meta=dict(head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
         input=INCUMBENT,settings=vars(opt),code={k:sha(HERE/k)for k in known},solver=sha(paired.EXE),
         policy='move5 mixed tight',jobs=JOBS,threads=1)
    start=perf_counter()
    collected=[]
    with ProcessPoolExecutor(JOBS,initializer=paired.initialize) as pool:
        for j,results in enumerate(pool.map(investigate,batch),1):
            collected.extend(results)
            if j%16==0 or j==len(batch):print(j,len(collected),round(perf_counter()-start,1),'seconds',flush=True)
    assert all(sha(HERE/k)==v for k,v in meta['code'].items())
    with (out/'pairs.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=collected[0].keys(),lineterminator='\n');w.writeheader();w.writerows(collected)
    meta['digest']=sha(out/'pairs.csv')
    (out/'setting.json').write_text(json.dumps(meta,indent=2,sort_keys=True)+'\n',newline='\n')
    summarize(collected)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--count',type=int,default=95)
    p.add_argument('--sites',type=int,default=24)
    run(p.parse_args())
