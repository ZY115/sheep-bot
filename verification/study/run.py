"""Matched Windows experiments. Run from the repository root, one batch at a time."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics as stats
import subprocess
import sys

BASE=Path('out/study')
CASES=(5,46,4,45,49,51,62,101)
VARIANTS=('base','contract','strict','ltr','rtl','ties')


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rows(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def indexed(path):
    data=rows(path)
    cases={int(r['case']):r for r in data}
    assert len(cases)==len(data)>0 and not any(int(r.get('invalid',0)) for r in data)
    return cases


def summary(data):
    def p(col,q):
        a=sorted(float(x[col]) for x in data.values())
        return round(a[math.ceil(len(a)*q)-1],3)
    return dict(n=len(data),wins=sum(int(x['win']) for x in data.values()),
                steps=round(stats.mean(int(x['steps']) for x in data.values()),2),
                median_ms=p('ms',.5),p95_ms=p('ms',.95),
                visits=round(stats.mean(int(x['visits_incl_review']) for x in data.values())),
                interventions=sum(int(x.get('guard',0)) for x in data.values()))


def pair(a,b):
    assert a.keys()==b.keys() and all(a[i]['n']==b[i]['n'] for i in a)
    n=len(a)
    differences=[int(b[i]['win'])-int(a[i]['win']) for i in a]
    plus,minus=differences.count(1),differences.count(-1)
    delta=stats.mean(differences)
    width=1.96*stats.stdev(differences)/math.sqrt(n)
    m=plus+minus
    p=min(1,2*sum(math.comb(m,i) for i in range(min(plus,minus)+1))/(1<<m))
    return dict(gained=plus,lost=minus,delta_pp=round(100*delta,3),
                ci95_pp=[round(100*(delta-width),3),round(100*(delta+width),3)],
                p=p,paths_changed=sum(a[i]['path']!=b[i]['path'] for i in a))


def run(name,dataset='dev',variant='base',ids=None,build='build',jobs=16,**opts):
    src=BASE/dataset
    dest=BASE/name
    exe=(BASE/build)/(variant+'.exe')
    config=exe.with_suffix('.json')
    assert sha(exe)==json.loads(config.read_text())['exe']
    cases=indexed(src/'manifest.csv')
    if ids is None:
        id_file=src/'all.ids'
        ids=list(map(int,id_file.read_text().split()))
        assert set(cases)==set(ids)
    else:
        ids=list(ids)
        id_file=BASE/(name.replace('/','-')+'.ids')
        id_file.write_text(''.join(f'{i}\n' for i in ids))
    assert ids and len(set(ids))==len(ids)
    if dest.exists():
        raise FileExistsError(dest)
    for i in ids:
        assert sha(src/f'{i}.txt')==cases[i]['sha256']
    env={k:v for k,v in os.environ.items() if not k.startswith('STUDY_')}
    env.update(dict(GUARD='4',LATE='0',SIMS='240',HARD='10',MILLIS='0',MOST='12',STUDY_NET='',
                    DETAILS='0',PROFILE='0',JOBS=str(jobs)))
    env.update({k:str(v) for k,v in opts.items()})
    model=sha(env['STUDY_NET'] or 'solver/blind.bin')
    agent=sha(env['STUDY_AGENT']) if env.get('STUDY_AGENT') else None
    value=sha(env['STUDY_VALUE']) if env.get('STUDY_VALUE') else None
    face=sha(env['STUDY_FACE']) if env.get('STUDY_FACE') else None
    height=sha(env['STUDY_HEIGHT']) if env.get('STUDY_HEIGHT') else None
    extra={k:sha(env['STUDY_'+k.upper()]) for k in ('other','third','later','risk','links','reader','switch','pause','batch_plan','contrast','exposure','scout','router','pivot') if env.get('STUDY_'+k.upper())}
    print('run',name,variant,dataset,opts,flush=True)
    subprocess.run([exe,src,id_file,dest],check=True,env=env)
    info=dict(build=sha(config),dataset=dataset,manifest=sha(src/'manifest.csv'),ids=sha(id_file),
              parameters=dict(JOBS=jobs,**opts),results=sha(dest/'games.csv'))
    info.update(exe=sha(exe),model=model,agent=agent,value=value,face=face,height=height,
                settings={k:env[k] for k in sorted(env) if k.startswith('STUDY_') or
                          k in ('GUARD','LATE','SIMS','HARD','MILLIS','MOST','DETAILS','PROFILE','JOBS')})
    info.update(extra)
    for key,digest in extra.items():assert sha(env['STUDY_'+key.upper()])==digest
    assert model==sha(env['STUDY_NET'] or 'solver/blind.bin')
    if agent:assert agent==sha(env['STUDY_AGENT'])
    if value:assert value==sha(env['STUDY_VALUE'])
    if face:assert face==sha(env['STUDY_FACE'])
    if height:assert height==sha(env['STUDY_HEIGHT'])
    (dest/'meta.json').write_text(json.dumps(info,indent=2)+'\n')
    data=indexed(dest/'games.csv')
    assert set(data)==set(ids)
    print(summary(data),flush=True)
    return data


def trace_diff(f,g):
    a=rows(f);b=rows(g)
    assert all(None not in r and None not in r.values() for r in a+b)
    def first(keys):
        for x,y in zip(a,b):
            for k in keys:
                if x[k]!=y[k]:
                    return f"{int(x['after'])+1}/{x['review_call']}/{k}"
        return 'equal' if len(a)==len(b) else 'length'
    x=[r for r in a if r['action'].strip()]
    y=[r for r in b if r['action'].strip()]
    # Tile indices are frame-local. Only compare actions up to the first line difference.
    def action():
        for r,s in zip(x,y):
            if r['action']!=s['action']:
                return f"{int(r['after'])+1}: {r['action'].strip()} -> {s['action'].strip()}"
        return 'equal' if len(x)==len(y) else 'length'
    return dict(first_field=first(list(a[0])),first_draw=first(['draw']),
                first_choice=action(),first_guard=first(['guard']))


def p0(reference):
    ref=indexed(reference)
    assert len(ref)==1280
    folder=BASE/'p0'
    results=[]
    for j,variant in enumerate(VARIANTS):
        data=run('p0/'+variant,'hold',variant,CASES,DETAILS=1)
        if not j:
            for i in CASES:
                assert all(data[i][k]==ref[i][k] for k in ('win','steps','path','visits_incl_review','review','change'))
        for i in CASES:
            diff=trace_diff(folder/'base'/f'{i}.csv',folder/variant/f'{i}.csv')
            results.append(dict(variant=variant,case=i,win=data[i]['win'],path=data[i]['path'],**diff))
    with (folder/'first.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
    for jobs in [8,12,16]:
        batch=run(f'p0/repeat-{jobs}','hold','base',CASES,jobs=jobs,DETAILS=1)
        for i in CASES:
            assert batch[i]['path']==ref[i]['path']
            assert sha(folder/'base'/f'{i}.csv')==sha(folder/f'repeat-{jobs}'/f'{i}.csv')


def ladder():
    ref=None
    for label,guard,late in [('stock',4,0),('plain',0,0),('clear',1,0),('reserve',2,0),
                             ('order',3,0),('late',4,60)]:
        d=run('dev-'+label,GUARD=guard,LATE=late)
        if ref: print(pair(ref,d),flush=True)
        else: ref=d


if __name__=='__main__':
    if sys.argv[1]=='p0':p0(sys.argv[2])
    elif sys.argv[1]=='ladder':ladder()
    else:raise SystemExit('p0 <reference.csv> | ladder')
