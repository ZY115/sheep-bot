"""Diagnostic for repeatability across isolated and shared proposal calls."""
from foundation import *
sys.path.insert(0,str(HERE))
import match,panel,control,shield,fork_review
from predict import key
from analog import gain
from concurrent.futures import ProcessPoolExecutor
import argparse,os


def trace(job):
    keys,index,step,shared=job
    params=[fork_review.load(k)[0]for k in keys]
    row=rows(WORK/'pilot')[index]
    stages=[]
    if shared:
        panel.initialize(params)
    for i,cfg in enumerate(params):
        if shared:
            match.config,match.policy,match.longer,match.probes=panel.list_of_players[i]
        else:match.initialize(cfg)
        old=control.proposal
        before=match.policy.voters.estimate
        log=[]
        def run(s,stock,order,first,protect):
            data=before(s,stock,order,first,protect)
            if log and step-2<=log[-1]['step']<=step+1:
                values=[]
                for k,r in data.items():
                    values.append((k,round(gain(r,cfg),7),r[7],r[18],r[22]))
                log[-1]['score']=values
            return data
        def record(s,stock,used,steps,*args):
            a,b=old(s,stock,used,steps,*args)
            log.append(dict(step=steps,input=fork_review.fingerprint(s,stock,steps)[:10],base=key(b),line=a.line))
            return a,b
        control.proposal=record
        match.policy.voters.estimate=run
        try:r=match.episode(row)
        finally:
            control.proposal=old
            match.policy.voters.estimate=before
        stages.append(dict(index=index,arm=cfg.name,path=r['path'][:12],edits=r['edits'],log=log))
    return dict(worker=os.getpid(),cached=shared,series=len(keys),final=stages[-1])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--index',type=int,default=784)
    p.add_argument('--step',type=int,default=226)
    p.add_argument('--jobs',type=int,default=4)
    a=p.parse_args()
    todo=[(['closeG4'],a.index,a.step,False),(['closeG1','closeG2','closeG3','closeG4'],a.index,a.step,False)]
    # Start each sample in a fresh process to avoid accidentally stacking wrappers.
    todo+= [(t[0],t[1],t[2],True)for t in todo]
    out=[]
    for _ in range(2):
        with ProcessPoolExecutor(a.jobs,max_tasks_per_child=1) as executor:
            for record in executor.map(trace,todo):
                out.append(record)
                q=record['final']
                print(record['cached'],record['series'],q['path'],q['edits'],flush=True)
    ref=out[0]['final']['log']
    for r in out[1:4]:
        for u,v in zip(ref,r['final']['log']):
            if u!=v:
                print('first change',r['cached'],r['series'],u,v,flush=True)
                break
    assert all(r['final']==out[0]['final'] for r in out)
    assert a.name.isalnum()
    with (WORK/(a.name+'.json')).open('x',newline='\n')as f:json.dump(out,f,indent=2)
