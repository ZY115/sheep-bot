"""Produce a matched single-step control and a forced-prefix training set."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
from rounds import ARMS
from run import BASE,sha,indexed


def collect(a):
    if not __debug__ or not 0<a.rate<=100 or not 1<=a.jobs<=16:
        raise ValueError('Invalid prefix experiment')
    p=ARMS[a.teacher]
    assert not set(p)&{'CHAIN','PAUSE','STAGE','DRAW','RESERVE','TIGHT'}
    e={k:v for k,v in os.environ.items()if not k.startswith('STUDY_')}
    settings={'STUDY_'+k:str(v) for k,v in p.items()if k!='GUARD'}
    e.update(settings)
    out=BASE/a.name
    out.mkdir(exist_ok=False)
    src=Path(__file__).parent
    files=[src/'gpu'/x for x in ('prefix_cases.cpp','duals.cpp','after.cpp','pause.hpp','flow.hpp',
                                'observed.hpp','diverse.hpp','stage.hpp')]
    def meta():
        return dict(parameters=vars(a),expo=settings,exe=sha(a.exe),
                    weights={v:sha(v) for v in settings.values()if v.endswith('.bin')},
                    code={f.name:sha(f)for f in files+[src/'prefix_run.py']})
    record=meta()
    (out/'setup.json').write_text(json.dumps(record,indent=2,default=str)+'\n')
    for control in [True,False]:
        dst=out/('teacher' if control else 'batch')
        subprocess.run([a.exe,dst,str(a.games),str(a.seed),str(a.jobs),
                        str(0 if control else a.rate),str(0 if control else a.check)],env=e,check=True)
    assert meta()==record
    t,b=[indexed(out/f/'cases.csv')for f in ['teacher','batch']]
    assert set(t)==set(b)==set(range(a.games))
    for j in t:
        assert all(t[j][k]==b[j][k]for k in ['case','steps','path','win','n'])
        assert int(b[j]['checked'])==(int(b[j]['rows'])if j<a.check else 0)
        assert int(b[j]['plans'])<=int(b[j]['rows'])<=5*int(b[j]['plans'])
    report={k:sum(int(m[k])for m in b.values())for k in list(b[0])[5:]+['win']}
    assert (out/'batch/records').stat().st_size==292*report['rows']
    assert (out/'teacher/records').stat().st_size==0
    report['files']={f:sha(out/f)for f in ('teacher/cases.csv','teacher/params.json','batch/cases.csv',
                                        'batch/params.json','batch/records','setup.json')}
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('seed',type=int)
    p.add_argument('games',type=int)
    p.add_argument('--exe',type=Path,default=BASE/'prefix-cases.exe')
    p.add_argument('--jobs',type=int,default=4)
    p.add_argument('--teacher',default='duet2e4000d')
    p.add_argument('--rate',type=int,default=40)
    p.add_argument('--check',type=int,default=16)
    collect(p.parse_args())
