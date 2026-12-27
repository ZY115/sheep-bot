"""Locate irrevocable moves separately from the first same-symbol exchange."""
from pathlib import Path
from argparse import ArgumentParser
import subprocess
import statistics
import json
from record import BASE,write,sha,rows,indexed
from diagnose import check_path


def bad(routes,r):
    side=int(r['change']=='-1')
    return list(map(int,(routes/(r['case']+'.local')).read_text().splitlines()[side].split()))


def run(d,out,exe,jobs,budget):
    out.mkdir(exist_ok=False,parents=True)
    root=BASE/'pilot'
    known=indexed(root/'manifest.csv')
    cert=json.loads((d/'certificates.json').read_text())
    assert cert['repairs']==sha(d/'repairs.csv')
    selected=indexed(d/'repairs.csv')
    ids=out/'ids'
    paths={}
    for i,r in selected.items():
        assert sha(root/f'{i}.txt')==known[i]['sha256']
        taps=paths[i]=bad(d/'routes',r)
        assert len(taps)==int(r['lost_steps'])
        write(out/f'{i}.taps.csv',[dict(case=i,after=j,step=j+1,tile=x,judge=x)
                                    for j,x in enumerate(taps)])
    ids.write_text(''.join(f'{i}\n'for i in sorted(selected)))
    dest=out/'diagnostic'
    subprocess.run([exe,root,ids,out,dest,str(jobs),str(budget),'0','32'],check=True)
    t=indexed(dest/'cases.csv')
    assert t.keys()==selected.keys()
    result=[]
    for i,r in selected.items():
        entry=t[i]
        taps=paths[i]
        assert int(entry['steps'])==len(taps)
        deck=[tuple(map(int,s.split()))for s in (root/f'{i}.txt').read_text().splitlines()]
        lo,hi=int(entry['lo']),int(entry['hi'])
        if lo>=0:
            w=list(map(int,(dest/f'{i}.witness').read_text().split()))
            assert w[:lo]==taps[:lo]
            check_path(deck,w,True)
        lo=max(lo,int(r['certified_to']))
        assert int(r['first'])<=lo<hi<=len(taps)
        result.append(dict(case=i,group=r['group'],change=r['change'],first=r['first'],
            confirmed=lo,impossible=hi,boundary=hi if lo+1==hi else '',
            delay_min=lo+1-int(r['first']),delay_max=hi-int(r['first']),lost_steps=len(taps),
            forced_tail=len(taps)-hi,nodes=entry['nodes']))
    write(out/'lag.csv',result)
    summary={}
    for tag,sign in [('gain',1),('loss',-1)]:
        sample=[r for r in result if int(r['change'])==sign]
        settled=[r for r in sample if r['boundary']]
        summary[tag]=dict(total=len(sample),exact=len(settled),
            min_delay=min(r['delay_min']for r in sample),
            median_range=[statistics.median(r[f]for r in sample)for f in ('delay_min','delay_max')],
            min_ten=sum(r['delay_min']>=10 for r in sample),
            median_forced_tail=statistics.median(r['forced_tail']for r in settled)if settled else None)
    print(d.name,summary,flush=True)
    info=dict(manifest=sha(root/'manifest.csv'),repairs=cert['repairs'],judge=sha(exe),
       script=sha(__file__),jobs=jobs,proof=budget,edge=0,guide=32,
       table=sha(out/'lag.csv'),totals=summary)
    (out/'intervals.json').write_text(json.dumps(info,sort_keys=True,indent=2)+'\n')


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('output',type=Path)
    p.add_argument('repairs',type=Path,nargs='+')
    p.add_argument('--judge',type=Path,default=BASE/'judge52.exe')
    p.add_argument('--jobs',type=int,default=1)
    p.add_argument('--budget',type=int,default=100000)
    a=p.parse_args()
    if not __debug__:raise RuntimeError('Run without -O')
    for d in a.repairs:run(d,a.output/d.name,a.judge,a.jobs,a.budget)
