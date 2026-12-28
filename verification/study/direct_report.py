"""Post-hoc error attribution for the public, one-step controller.

Do not use these labels as a policy. They can depend on the actual hidden
assignment. Only a win after the intervention is proof for that continuation.
"""
from collections import Counter,defaultdict
import argparse
import csv
from itertools import groupby
import json
from pathlib import Path
from diagnose import proof
from run import BASE,rows,indexed,sha
from record import write,pack

TRACE=BASE/'direct-trace'
PILOT=BASE/'pilot'
POLICY=BASE/'pilot24/vs16000n3'


def identify():
    source=indexed(PILOT/'manifest.csv')
    expected=indexed(POLICY/'games.csv')
    traced=indexed(TRACE/'trace.csv')
    assert len(traced)==1600 and traced.keys()==expected.keys()==source.keys()
    losses=[]
    for i,r in traced.items():
        assert r['n']==source[i]['n']
        assert all(r[k]==expected[i][k] for k in ('n','win','steps','path'))
        taps=rows(TRACE/f'{i}.taps.csv')
        code=0
        for j,tap in enumerate(taps):
            assert int(tap['case'])==i and int(tap['step'])==j+1 and int(tap['after'])==j
            code=(code*0x9E3779B97F4A7C15+int(tap['judge'])+1)&((1<<64)-1)
        assert code==int(r['path']) and len(taps)==int(r['steps'])
        if int(r['win'])==0:losses.append(i)
    assert len(losses)==734
    return source,sorted(losses)


def lists(path,values):
    body=''.join(str(z)+'\n' for z in values)
    if path.exists():
        assert path.read_text()==body
    else:
        with path.open('x') as f:f.write(body)


def combine(names,losses):
    table={}
    for d in names:
        cases=indexed(BASE/d/'cases.csv')
        if not table:assert sorted(cases)==losses
        for i,v in cases.items():
            assert i in losses and v['status'] in ('unknown','initial','lost')
            lo,hi=int(v['lo']),int(v['hi'])
            assert -1<=lo<hi<=int(v['steps']) and (hi==lo+1)==(v['status']!='unknown')
            if i in table:
                a=table[i]
                assert a['n']==v['n'] and a['steps']==v['steps']
                assert max(int(a['lo']),lo)<min(int(a['hi']),hi)
                if int(a['hi'])-int(a['lo'])<=hi-lo:continue
            table[i]=dict(v,dir=BASE/d)
    return table


def pivots(table,path):
    ready={i:int(r['lo']) for i,r in sorted(table.items()) if r['status']=='lost'}
    lists(BASE/(path+'.pivots'),(f'{i} {p}' for i,p in ready.items()))
    lists(BASE/(path+'.open'),(i for i,r in sorted(table.items()) if r['status']=='unknown'))
    print(Counter(r['status'] for r in table.values()),flush=True)
    return ready


def decision(case,group,r,moves,picked,pivot,truth,rollout):
    at=int(moves[0]['after'])
    actual=int(picked['judge'])
    distance=pivot-at
    assert [int(u['rank']) for u in moves]==list(range(1,len(moves)+1))
    assert len(moves)>1 and {int(u['choices']) for u in moves}=={len(moves)}
    assert sorted(int(u['raw']) for u in moves)==list(range(1,len(moves)+1))
    legal={int(u['judge']):u for u in truth.values() if u['legal']=='1'}
    assert sorted(legal)==sorted(int(u['judge']) for u in moves)
    for x in moves:
        j=int(x['judge'])
        assert (j==actual)==(x['rank']=='1')
        assert distance==int(x['distance'])>=0 and case==int(x['case'])
        assert x['tray']==legal[j]['tray'] and r['n']==rollout['n']
        assert at<int(x['steps'])<=int(r['n']) and int(x['win'])==int(x['steps']==r['n'])
        x['label']=int(legal[j]['status'])
        assert x['label'] in (-1,0,1)
        if x['win']=='1':assert x['label']!=0
    top=moves[0]
    assert top['steps']==r['steps'] and top['win']=='0'
    assert top['label']==int(distance>0)
    assert any(x['label']==1 for x in moves)
    good=[u for u in moves if u['win']=='1']
    live=[u for u in moves if u['label']==1]
    known=all(u['supported']=='1' for u in moves)
    def first(pool,key='rank'):
        return min((int(x[key]) for x in pool),default=0)
    k=int(top['graph'])//8 if known else -1
    f=int(top['bright'])//8 if known else -1
    bits=dict(group=group,case=case,after=at,distance=distance,lag=int(r['steps'])-pivot-1,
              left=int(r['n'])-at,tray=top['tray'],choices=len(moves),held=top['held'],
              pile=top['pile'],hit=top['hit'],pairs=top['pairs'],locked=top['locked'],
              top_raw=int(top['raw']),top_probability=float(top['prior']),
              complete=int(known),top_graph=k,top_bright=f,best=int(top['maximum']) if known else -1,
              live=len(live),unknown=sum(int(u['label']==-1) for u in moves),first_live=first(live),
              wins=len(good),rescued=int(bool(good)),rank=first(good),raw=first(good,'raw'),
              second=int(first(good)==2),top3=int(0<first(good)<=3),top5=int(0<first(good)<=5),
              top8=int(0<first(good)<=8),same=sum(int(x['same']) for x in good),
              fewer=sum(known and int(x['graph'])//8<k for x in good),
              equal=sum(known and int(x['graph'])//8==k for x in good),
              more=sum(known and int(x['graph'])//8>k for x in good),
              pile_wins=sum(int(x['pile'])>0 for x in good),
              max_steps=max(int(x['steps']) for x in moves))
    return bits


def analyze(table,source,ready,counter,out):
    folders=[BASE/name for name in counter.split(',')]
    seq={};origins={}
    for folder in folders:
        added=indexed(folder/'trace.csv')
        assert not seq.keys()&added.keys()
        seq.update(added)
        origins.update({i:folder for i in added})
    assert sorted(seq)==list(ready)
    each=[]
    games=[]
    arms=[]
    digest={}
    for case,r in sorted(table.items()):
        taps,actual,labels=proof(case,r,TRACE,source[case],PILOT)
        if case not in ready:continue
        at=ready[case]
        stats=seq[case]
        assert all(stats[k]==r[k] for k in ('n','steps')) and stats['win']=='0'
        file=origins[case]/f'{case}.decisions.csv'
        digest[case]=sha(file)
        captures=[]
        for key,batch in groupby(rows(file),key=lambda r:r['after']):
            batch=list(batch)
            pos=decision(case,source[case]['group'],r,batch,actual[key],at,labels[key],stats)
            captures.append(pos)
            arms.extend(batch)
        assert sum(b['distance']==0 for b in captures)==1
        assert len(captures)==int(stats['positions'])
        for col,key in [('choices','probes'),('wins','wins'),('rescued','recoverable')]:
            assert sum(q[col] for q in captures)==int(stats[key])
        rescues=[b['distance'] for b in captures if b['rescued']]
        near=min(rescues,default=-1)
        games.append(dict(case=case,group=source[case]['group'],after=at,lag=int(r['steps'])-at-1,
                       near=near,**{k:stats[k] for k in ('steps','n','positions','recoverable','probes','wins')}))
        each+=captures
    summaries=[]
    for d in sorted(set(q['distance'] for q in each)):
        matches=[b for b in each if b['distance']==d]
        row=dict(distance=d,positions=len(matches),cumulative=sum(0<=g['near']<=d for g in games))
        for k in ('choices','live','unknown','wins','rescued','second','top3','top5','top8','complete'):
            row[k]=sum(b[k] for b in matches)
        summaries.append(row)
        print(d,len(matches),row['rescued'],row['second'],row['top5'],row['cumulative'],flush=True)
    out.mkdir(parents=True,exist_ok=False)
    head=[dict({k:v for k,v in r.items() if k not in ('ms','dir')},source=r['dir'].name)
          for i,r in sorted(table.items())]
    write(out/'boundary.csv',head)
    write(out/'rescues.csv',games)
    write(out/'positions.csv',each)
    write(out/'distance.csv',summaries)
    tmp=folders[-1]/'options.csv'
    write(tmp,arms)
    pack(tmp,out/'options.csv.gz')
    metadata=dict(choices=sha(tmp),cases=digest,
              sha256={f.as_posix():sha(f) for f in [TRACE/'trace.csv',POLICY/'meta.json',PILOT/'manifest.csv',
                      *(d/'trace.csv' for d in folders),BASE/'branch.exe',BASE/'certify2.exe']})
    (out/'branch.json').write_text(json.dumps(metadata,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('judges',nargs='*')
    p.add_argument('--prefix',default='direct')
    p.add_argument('--counter')
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    source,losses=identify()
    lists(BASE/'direct-loss.ids',losses)
    if a.judges:
        table=combine(a.judges,losses)
        ready=pivots(table,a.prefix)
        if a.counter:analyze(table,source,ready,a.counter,a.out)
