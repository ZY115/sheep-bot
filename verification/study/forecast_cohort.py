"""Compare next-symbol predictions on the same complete public histories."""
from bisect import bisect_left,bisect_right
from pathlib import Path
import argparse
import json
import math
import os
import subprocess
from record import BASE,readset,sha,write,indexed

METHODS=['flat','base','tilt','mix']


def compare(data,groups,output):
    def score(indices,group,key='all'):
        n=len(indices)
        def values(field):
            return [float(data[i][key+'_'+field])for i in indices]
        total=sum(values('targets'))
        possible=sum(values('supported'))
        outside=sum(values('outside'))
        assert 0<total and 0<=possible<=total
        results=[]
        for method in METHODS:
            metrics={m:sum(values(method+'_'+m))/total for m in ('nll','brier','top')}
            differences=[x-y for x,y in zip(values(method+'_nll'),values('base_nll'))]
            diff=sum(differences)/total
            radius=1.96*math.sqrt(n/(n-1)*sum((d-diff*s)**2 for d,s in
                                               zip(differences,values('targets'))))/total
            results.append(dict(group=group,subset=key,method=method,games=n,targets=int(total),
                                supported=int(possible),outside=int(outside),**metrics,
                                delta=diff,low=diff-radius,high=diff+radius))
        assert abs(results[0]['nll']-math.log(15))<1e-8
        assert abs(results[0]['brier']-14/15)<1e-8
        assert abs(results[0]['top']-1/15)<1e-8
        return results
    groups={i:groups[i]['group']for i in data}
    samples=[('all',list(data))]
    samples += [(label,[i for i in data if groups[i]==label])for label in sorted(set(groups.values()))]
    table=[row for group,index in samples for key in ('all','pile') for row in score(index,group,key)]
    write(output/'scores.csv',table)
    for r in table:
        if r['group']=='all'and r['method']=='mix':print(r)
    # AUC is the probability a structured game gives more evidence of
    # clustering than an unstructured 15-symbol game, with half credit
    # for ties. Thresholds use natural logarithms. No unavailable
    # observation contributes to this conditional AUC.
    evidence=[]
    for after in (0,24,48,96,144):
        def gather(ids):
            out=[]
            for i in ids:
                r=data[i]
                status=int(r['available'+str(after)])
                assert (status!=-1)==(int(r['steps'])>after)
                if status==1:
                    assert int(r['unique'+str(after)])<=15
                    out.append(float(r['evidence'+str(after)]))
            return sorted(out)
        null=gather([i for i in data if groups[i]=='random'])
        assert null
        for label,ids in samples[1:]:
            measured=gather(ids)
            auc=''
            if measured:
                auc=sum(bisect_left(null,v)+bisect_right(null,v)for v in measured)/(2*len(null)*len(measured))
            evidence.append(dict(after=after,group=label,games=len(ids),available=len(measured),
                                 null=len(null),auc=auc,below_one=sum(v<0 for v in measured),
                                 below_quarter=sum(v<-math.log(4)for v in measured),
                                 over_four=sum(v>=math.log(4)for v in measured),
                                 over_sixteen=sum(v>=math.log(16)for v in measured)))
    write(output/'evidence.csv',evidence)


def run(a):
    _,m,saved=readset(a.arm)
    assert m['dataset'] in ('pilot','screen16')
    deck=BASE/m['dataset']
    cfg={k:str(v)for k,v in m['parameters'].items() if k.startswith('STUDY_')}
    assert all(sha(cfg['STUDY_'+k.upper()])==m[k] for k in ('agent','other','height'))
    env={k:v for k,v in os.environ.items() if not k.startswith('STUDY_')}
    cases=indexed(deck/'manifest.csv')
    order=deck/'all.ids'
    assert sha(order)==m['ids'] and len(cases)==len(saved)
    assert all(sha(deck/f'{i}.txt')==r['sha256']for i,r in cases.items())
    a.output.mkdir()
    trials=a.output/'trials.csv'
    subprocess.run([a.exe,deck,order,trials,str(a.jobs)],env={**env,**cfg},check=True)
    data=indexed(trials)
    assert data.keys()==saved.keys()
    for i,r in data.items():
        assert all(r[k]==saved[i][k]for k in ('n','steps','path'))
        for k in ('targets','supported','outside'):
            assert 0<=int(r['pile_'+k])<=int(r['all_'+k])
        assert int(r['all_targets'])+int(r['all_outside'])<=int(r['n'])
    compare(data,cases,a.output)
    info=dict(arm=a.arm,exe=sha(a.exe),script=sha(__file__),jobs=a.jobs,games=m['results'],
              source={n:sha(Path(__file__).parent/n)for n in
                      ('forecast_cohort.cpp','forensics.cpp','gpu/cohort.hpp','gpu/balanced.hpp')},
              manifest=m['manifest'],ids=m['ids'],trials=sha(trials),
              scores=sha(a.output/'scores.csv'),evidence=sha(a.output/'evidence.csv'))
    (a.output/'report.json').write_text(json.dumps(info,indent=2,sort_keys=True)+'\n')


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Use assertions')
    cli=argparse.ArgumentParser()
    cli.add_argument('output',type=Path)
    cli.add_argument('arm')
    cli.add_argument('--jobs',type=int,default=16)
    cli.add_argument('--exe',type=Path,default=BASE/'forecast-cohort.exe')
    run(cli.parse_args())
