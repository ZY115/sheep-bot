"""Combine independent post-game certificates and re-score their last live views."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
import json
from pathlib import Path
from statistics import median
import os
import subprocess
from record import BASE,readset,write,pack,indexed,sha,rows
from diagnose import check_path


def data(d,case):
    return [int(r['judge'])for r in rows(d/f'{case}.taps.csv')]


def locate(p,other):
    lag=indexed(p/'lag.csv')
    evidence={i:[int(r['confirmed']),int(r['impossible']),p/'diagnostic']for i,r in lag.items()}
    assert all(int(r['lo'])==evidence[i][0]for i,r in indexed(p/'diagnostic/cases.csv').items())
    summary=[]
    probes=[p/'f1']
    if p==other:probes.extend([p/'f2',p/'back1'])
    probes.append(other/'separate')
    for dest in probes:
        spec=json.loads((dest/'check.json').read_text())
        assert sha(dest/'bounds.csv')==spec['csv']
        assert sha(dest.with_suffix('.ids'))==spec['ids']
        summary.append(dict(run=dest.name,**spec))
        for i,r in indexed(dest/'bounds.csv').items():
            if i not in lag:continue
            if p!=dest.parent and data(p,i)!=data(dest.parent,i):continue
            lo,hi,w=evidence[i]
            l,h=int(r['lo']),int(r['hi'])
            if l>lo:lo,w=l,dest
            evidence[i]=lo,min(hi,h),w
            assert lo<min(hi,h)
    return lag,evidence,summary


def report(p,peer,archive,exe):
    arm=p.name
    x,m=BASE/'xd1'/arm,BASE/'mend1'/arm
    out=archive/arm
    out.mkdir(exist_ok=False,parents=True)
    a=json.loads((x/'report.json').read_text())
    b=json.loads((m/'certificates.json').read_text())
    c=json.loads((p/'intervals.json').read_text())
    assert a['pairs']==b['pairs']==sha(x/'pairs.csv')
    assert b['repairs']==c['repairs']==sha(m/'repairs.csv')
    assert c['table']==sha(p/'lag.csv')
    lag,ev,summary=locate(p,peer)
    assert all(h==l+1 for l,h,_ in ev.values())
    assert c['manifest']==sha(BASE/'pilot/manifest.csv')
    new=readset(a['arm'])[1]
    assert new['results']==a['new']
    cfg={k:str(v)for k,v in new['parameters'].items()if k.startswith('STUDY_')}
    env={k:v for k,v in os.environ.items()if not k.startswith('STUDY_')}
    query=p/'critical.ids'
    query.write_text(''.join(f"{i} {l} {lag[i]['change']}\n" for i,(l,h,w) in sorted(ev.items())))
    scores=p/'critical.csv'
    if not scores.exists():
        subprocess.run([exe,BASE/'pilot',p,query,scores],env={**env,**cfg},check=True)
    views=defaultdict(list)
    for r in rows(scores):views[int(r['case'])].append(r)
    assert views.keys()==lag.keys()
    results=[]
    extra=[]
    counter=p/'alternative'
    counter.mkdir(exist_ok=True)
    for i,(l,h,w) in sorted(ev.items()):
        deckfile=BASE/'pilot'/f'{i}.txt'
        deck=[tuple(map(int,s.split())) for s in deckfile.read_text().splitlines()]
        line=data(p,i)
        check_path(deck,line,False)
        path=list(map(int,(w/f'{i}.witness').read_text().split()))
        assert path[:l]==line[:l] and path[l]!=line[l]
        check_path(deck,path,True)
        t=lag[i]
        cand=views[i]
        assert all(int(row['after'])==l and int(row['first'])+1==int(t['first'])and
                   row['change']==t['change']for row in cand)
        a0=cand[0]
        assert line[l]==int(a0['raw'])
        selected='base' if t['change']=='1'else 'swap'
        alt='swap' if selected=='base'else 'base'
        assert a0[selected]=='1'
        rank=int(next(v['rank'] for v in cand if int(v['raw'])==path[l]))
        dest=int(next(v['raw'] for v in cand if v[alt]=='1'))
        same=dest==line[l]
        answer,mode=0,'same'
        if not same:
            clue=next(r for r in rows(p/'diagnostic'/f'{i}.labels.csv')
                      if int(r['after'])==l and int(r['judge'])==dest)
            answer,mode=int(clue['status']),clue['method']
            if answer==-1:
                f=counter/f'critical-{i}.csv'
                choices=rows(p/f'{i}.taps.csv')[:h]
                choices[-1].update(tile=dest,judge=dest)
                write(f,choices)
                judge=BASE/'exchange.exe'
                witness=f.with_suffix('.witness')
                budget=4000000
                res=subprocess.run([judge,deckfile,f,str(h),str(budget),str(budget),'1',witness],
                    check=True,text=True,capture_output=True)
                numbers=list(map(int,res.stdout.split(',')))
                assert numbers[0]==h
                answer=numbers[1]
                mode='exchange'
                extra.append(dict(case=i,exe=sha(judge),budget=budget,prune=1,values=numbers))
                if answer==1:
                    seq=list(map(int,witness.read_text().split()))
                    assert seq[:h]==line[:l]+[dest]
                    check_path(deck,seq,True)
        assert answer in (-1,0,1)
        results.append(dict(case=i,group=t['group'],change=t['change'],first=t['first'],wrong=h,
            delay=h-int(t['first']),since_last=l-int(a0['last']),changes=a0['choices'],
            next_valid_rank=rank,offered=len(cand),slot=a0['slot'],held=a0['in_bar'],
            tap_pile=a0['pile'],tail=len(line)-h,same_choice=int(same),other_live=answer,method=mode))
    totals={}
    for label,s in [('loss','-1'),('gain','1')]:
        sub=[r for r in results if r['change']==s]
        totals[label]=dict(n=len(sub),same=sum(r['same_choice']for r in sub),
            available=sum(r['other_live']==1 for r in sub),unknown=sum(r['other_live']==-1 for r in sub),
            first_gap=median(r['delay']for r in sub),last_gap=median(r['since_last']for r in sub),
            tail=median(r['tail']for r in sub),slots=Counter(r['slot'] for r in sub))
    write(out/'critical.csv',results)
    pack(x/'pairs.csv',out/'pairs.csv.gz')
    pack(m/'repairs.csv',out/'repairs.csv.gz')
    pack(p/'lag.csv',out/'lag.csv.gz')
    # No full boards, unplayed faces, individual click lists or judge coordinates.
    record=dict(form=a,repaired=b,initial=c,extra=extra,refine=summary,
       exe=sha(exe),script=sha(__file__),table=sha(out/'critical.csv'),totals=totals)
    (out/'report.json').write_text(json.dumps(record,sort_keys=True,indent=2)+'\n')
    print(arm,totals,flush=True)


if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('archive',type=Path)
    ap.add_argument('--exe',type=Path,default=BASE/'exchange-choices.exe')
    a=ap.parse_args()
    if not __debug__:raise RuntimeError('Run without -O')
    for flag in (0,2):
        report(BASE/'limit1'/f'ahead1f{flag}r0',BASE/'limit1/ahead1f2r0',a.archive,a.exe)
