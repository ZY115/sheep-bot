"""Re-run apparent winning switches with new shuffle outcomes.

Selection uses the retrospective pilot cohort. This is a diagnostic of
sensitivity to shuffle luck, not an estimate for all games.
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
import json
import foundation
from control import U
from autopsy import (NAME,WORK,HERE,history,signature,stock,INCUMBENT,sha,rows,board,paired,solver,
                     clone,play,finish,feature,legal,Action,S,JOBS,subprocess)

ORIGINAL='1690efa1effb112a6c42867c9c0504452f360af357ecc93c8651be8ed986cfcc'


def one(info):
    row,record,witness,draws=info
    b=board(row,'pilot')
    with paired.Process() as child:
        solver.warm(child)
        allsites=history(b,child,32)
        assert signature(b)==record['path']
        gaps={}
        if witness:
            gaps[int(witness['gap'])]='witness'
        # Last four-slot decision with shuffle and undo still available.
        # No requirement on whether an early wash actually succeeded here.
        for gap,(q,s,_,a,act) in enumerate(reversed(allsites)):
            if len(s.bar)==4 and stock(q)=={S,U} and not act.item:
                gaps[gap]='both' if gap in gaps else 'four'
                break
        rows=[]
        for gap,tag in gaps.items():
            q,s,ids,a,act=allsites[len(allsites)-gap-1]
            assert S in stock(q) and not s.mixed and act.item!=S
            # Incumbent and intervention both start from duplicated snapshots.
            def compare(salt):
                old=clone(q);new=clone(q)
                old.salt=salt;new.salt=salt
                play(old,s,ids,a,act)
                play(new,s,ids,a,Action(S),single=True)
                return finish(old,child),finish(new,child)
            old,new=compare(q.salt)
            assert old==b.remaining()
            if tag in ('witness','both'):assert not new
            oldwins=newwins=more=loss=0
            left=0
            for j in range(draws):
                x,y=compare(483219018267+int(row['case'])*8191+j)
                oldwins+=not x;newwins+=not y
                more+=bool(x) and not y
                loss+=bool(y) and not x
                left+=x-y
            rows.append(dict(case=row['case'],gap=gap,tag=tag,slots=len(s.bar),original=int(not new),
                         draws=draws,prior=oldwins,early=newwins,recovered=more,lost=loss,left_gain=left))
    return rows


def run(args):
    a=WORK/'recover95'/'pairs.csv'
    b=WORK/'trials'/NAME/'games.csv'
    assert sha(a)==ORIGINAL and sha(b)==INCUMBENT and args.out.isalnum() and 0<args.draws<=8000
    examples={}
    with a.open() as f:
        for r in csv.DictReader(f):
            if r['alt']=='S' and r['other']=='0' and r['single']!='0':
                examples.setdefault(r['case'],r)
    assert len(examples)==28
    allrows=rows(WORK/'pilot')
    with b.open() as f:
        batch=[(allrows[int(t['case'])],t,examples.get(t['case']),args.draws)for t in csv.DictReader(f)
              if int(t['no_return'])]
    assert len(batch)==95
    out=WORK/args.out
    out.mkdir()
    known=['autopsy.py','chance_check.py','match.py','shield.py','control.py','shelf.py','foundation.py']
    meta=dict(input=ORIGINAL,code={k:sha(HERE/k) for k in known},solver=sha(paired.EXE),threads=1,jobs=JOBS,
              head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),args=vars(args))
    results=[]
    start=perf_counter()
    with ProcessPoolExecutor(JOBS,initializer=paired.initialize) as pool:
        for k,part in enumerate(pool.map(one,batch),1):
            results+=part
            if k%16==0:print(k,len(results),round(perf_counter()-start,1),flush=True)
    assert all(sha(HERE/k)==v for k,v in meta['code'].items())
    with (out/'draws.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=results[0],lineterminator='\n');w.writeheader();w.writerows(results)
    meta['digest']=sha(out/'draws.csv')
    (out/'settings.json').write_text(json.dumps(meta,indent=2,sort_keys=True)+'\n',newline='\n')
    for kind in ('witness','four'):
        part=[r for r in results if r['tag'] in (kind,'both')]
        print(kind,len(part),'roots,',sum(t['original']for t in part),'original wins / new draws',
              {k:sum(t[k]for t in part)for k in ['draws','prior','early','recovered','lost','left_gain']},
              'positive/tied/negative roots',sum(t['prior']<t['early']for t in part),
              sum(t['prior']==t['early']for t in part),sum(t['prior']>t['early']for t in part),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out')
    p.add_argument('--draws',type=int,default=64)
    run(p.parse_args())
