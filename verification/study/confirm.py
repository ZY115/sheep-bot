"""One precommitted comparison on the independent Windows sample.

Run hold or dev separately for reproducibility checks. A confirmed plan
contains both parameter maps and input, model, runner and executable hashes.
It accepts no runtime arm or budget changes. Never merges results from runs.
"""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys
from run import BASE,indexed,sha,summary,pair,run
from inspect_plans import estimate
from rounds import ARMS,by_group

HERE=Path(__file__).resolve().parent
REFERENCE=HERE/'results'/'01-replay'/'cpu-v1'/'round-1.csv'
SIZES={'dev':320,'hold':1280,'lock':6400}
OPT={'SIMS':240,'HARD':10,'MOST':12,'MILLIS':0,'REVIEW':1,
     'MULTIPLIER':4,'REPEAT_REAL':0,'LATE':0,'DETAILS':0,'PROFILE':0}
JOBS=16


def write_once(file,obj):
    with file.open('x',encoding='utf8',newline='\n')as f:
        json.dump(obj,f,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)
        f.write('\n')


def parameters(arm):
    if arm=='stock':return dict(OPT,GUARD=4)
    config=ARMS[arm]
    if not config.get('AGENT') or set(config)&(set(OPT)|{'JOBS','NT'}):
        raise ValueError('Direct budget overrides are not allowed')
    d=dict(OPT,GUARD=config.get('GUARD',4))
    d.update({'STUDY_'+k:v for k,v in config.items()if k!='GUARD'})
    return d


def design(dataset,build,chosen):
    if dataset not in SIZES or not re.fullmatch(r'v[0-9]+',build) or chosen=='stock':
        raise ValueError('Invalid experiment')
    root=BASE/dataset
    manifest=indexed(root/'manifest.csv')
    size=SIZES[dataset]
    ids=list(map(int,(root/'all.ids').read_text().split()))
    assert sorted(ids)==sorted(manifest)==list(range(size))
    groups=Counter(r['group']for r in manifest.values())
    assert len(groups)==10 and set(groups.values())=={size//10}
    assert len({v['sha256']for v in manifest.values()})==size
    settings={arm:parameters(arm)for arm in ['stock',chosen]}
    files={'solver/net.bin','solver/blind.bin'}
    for params in settings.values():
        files.update(x for x in params.values()if isinstance(x,str)and x.endswith('.bin'))
    cfg=BASE/build/'agent.json'
    info=json.loads(cfg.read_text())
    assert info['variant']=='agent' and info['compiler']=='0.15.2'
    assert info['exe']==sha(BASE/build/'agent.exe')
    assert all(sha(BASE/build/'agent-src'/k)==v for k,v in info['staged'].items())
    return dict(schema=1,dataset=dataset,n=size,groups=groups,manifest=sha(root/'manifest.csv'),
                order=sha(root/'all.ids'),program=info['exe'],build=build,configuration=sha(cfg),
                revision=info['git'],compiler=info['compiler'],flags=info['flags'],jobs=JOBS,
                solver_threads=1,primary=chosen,policies=['stock',chosen],settings=settings,
                models={x:sha(x)for x in sorted(files)},
                inputs={name:sha(HERE/name)for name in
                        ('confirm.py','PROTOCOL.md','run.py','inspect_plans.py')},
                historical=sha(REFERENCE) if dataset=='hold' else None,
                rules=dict(p95_ratio=1.05,alpha=.05,ci_multiplier=1.96,illegal=0))


def prepare(dataset,build,chosen):
    d=design(dataset,build,chosen)
    folder=BASE/('confirm-'+dataset)
    folder.mkdir(exist_ok=False)
    path=folder/'selection.json'
    write_once(path,d)
    print(path,sha(path),flush=True)


def checked(folder,expected):
    path=folder/'selection.json'
    if sha(path)!=expected:raise ValueError('Selection digest mismatch')
    d=json.loads(path.read_text(encoding='utf8'))
    if folder!=BASE/('confirm-'+d['dataset']) or d!=design(d['dataset'],d['build'],d['primary']):
        raise ValueError('Validation design has changed')
    return d


def measured(folder,d,arm):
    meta=json.loads((folder/arm/'meta.json').read_text())
    assert meta['dataset']==d['dataset'] and meta['manifest']==d['manifest'] and meta['ids']==d['order']
    assert meta['build']==d['configuration'] and meta['exe']==d['program']
    assert meta['parameters']==dict(JOBS=d['jobs'],**d['settings'][arm])
    assert meta['results']==sha(folder/arm/'games.csv')
    table=indexed(folder/arm/'games.csv')
    assert len(table)==d['n']
    cases=indexed(BASE/d['dataset']/'manifest.csv')
    assert set(cases)==set(table)
    for i,r in table.items():
        assert r['n']==cases[i]['n'] and r['win'] in ('0','1') and int(r['invalid'])==0
        assert 0<=int(r['steps'])<=int(r['n'])
        assert (r['win']=='1')==(r['steps']==r['n'])
        assert 0<=float(r['ms'])<math.inf
    return table


def report(folder,d):
    control,chosen=d['policies']
    a,b=[measured(folder,d,arm)for arm in d['policies']]
    pairs=pair(a,b)
    before,after=[summary(data)for data in (a,b)]
    def p95(data):
        return sorted(float(x['ms'])for x in data.values())[math.ceil(.95*len(data))-1]
    proportion=p95(b)/p95(a)
    # Use unrounded values at the boundary.
    wins=[int(b[i]['win'])-int(a[i]['win']) for i in a]
    lower=statistics.mean(wins)-d['rules']['ci_multiplier']*statistics.stdev(wins)/math.sqrt(len(wins))
    valid=lower>0 and pairs['p']<d['rules']['alpha'] and proportion<=d['rules']['p95_ratio']
    cases=indexed(BASE/d['dataset']/'manifest.csv')
    families={}
    for group in sorted(d['groups']):
        sample=[i for i,v in cases.items()if v['group']==group]
        left,right=[{i:table[i] for i in sample}for table in (a,b)]
        families[group]=dict(stock=sum(int(v['win'])for v in left.values()),
                             candidate=sum(int(v['win'])for v in right.values()),**pair(left,right))
    result=dict(dataset=d['dataset'],selection=sha(folder/'selection.json'),outcomes=pairs,
                stock=before,candidate=after,p95_ratio=proportion,
                accepted=valid if d['dataset']=='lock' else None,invalid=0,by_group=families,
                requests={control:estimate(a),chosen:estimate(b)})
    if d['dataset']=='hold':
        v1=indexed(REFERENCE)
        result['replay']=dict(**pair(v1,a),changed={k:sum(a[i][k]!=v1[i][k]for i in a)
                         for k in ('win','steps','looks','path','visits_incl_review','change','review')})
    print(json.dumps({k:v for k,v in result.items() if k!='by_group'}),flush=True)
    return result


def execute(dataset,expected,action):
    folder=BASE/('confirm-'+dataset)
    d=checked(folder,expected)
    if action=='run':
        if sys.platform!='win32':raise RuntimeError('Windows experiment only')
        # Restore the default adaptive procedure. All the remaining knobs
        # are explicitly set or stripped by run(). No incidental trace paths.
        for key in ('ADAPT','TRACE','REVIEW','REPEAT_REAL','MULTIPLIER','NT'):
            os.environ.pop(key,None)
        for arm in d['policies']:
            checked(folder,expected)
            name=(folder/arm).relative_to(BASE).as_posix()
            if (folder/arm).exists():
                measured(folder,d,arm)
                print('Verified complete results',arm,flush=True)
                continue
            data=run(name,dataset,'agent',jobs=d['jobs'],build=d['build'],**d['settings'][arm])
            measured(folder,d,arm)
            write_once(folder/arm/'stats.json',dict(arm=arm,summary=summary(data),groups=by_group(dataset,data)))
    checked(folder,expected)
    out=report(folder,d)
    path=folder/'paired.json'
    if path.exists():assert json.loads(path.read_text())==out
    elif action=='run':write_once(path,out)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions must remain enabled')
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['setup','run','report'])
    p.add_argument('dataset',choices=list(SIZES))
    p.add_argument('--build')
    p.add_argument('--policy')
    p.add_argument('--expect')
    a=p.parse_args()
    if a.action=='setup':
        if not (a.build and a.policy) or a.expect:p.error('use --build and --policy')
        prepare(a.dataset,a.build,a.policy)
    else:
        if not a.expect or a.build or a.policy:p.error('use --expect')
        execute(a.dataset,a.expect,a.action)
