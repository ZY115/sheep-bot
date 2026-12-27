"""Re-run already scored games for a conditional inventory diagnostic only."""
import argparse
import os
import json
from pathlib import Path
from statistics import median
import subprocess
from record import BASE,readset,indexed,sha,write


def describe(sample):
    failed=[d for d in sample if d['win']=='0']
    out=dict(total=len(sample),failed=len(failed))
    for col in ['lag','deps_lag']:
        valid=[int(d[col])for d in failed if int(d[col])>=0]
        out[col]={'n':len(valid),'lead':sum(v>0 for v in valid),
                  'ten':sum(v>=10 for v in valid),'median':median(valid)if valid else None}
    if failed:
        out['spare']=median(int(d['final_slack'])for d in failed)
        out['inventory']=sum(int(d['final_slack'])==0 for d in failed)
    return out


def run(a):
    _,meta,scores=readset(a.arm)
    assert meta['dataset'] in ('pilot','screen16','unstructured','dev')
    folder=BASE/meta['dataset']
    manifest=indexed(folder/'manifest.csv')
    labels=a.groups.split(',')if a.groups else sorted(set(d['group']for d in manifest.values()))
    ids=[]
    for name in labels:
        cases=sorted(i for i,d in manifest.items() if d['group']==name)
        assert cases
        ids+=cases[:a.n]if a.n else cases
    assert all(sha(folder/f'{i}.txt')==manifest[i]['sha256'] for i in ids)
    env={k:v for k,v in os.environ.items()if not k.startswith('STUDY_')}
    cfg={k:str(v)for k,v in meta['parameters'].items()if k.startswith('STUDY_')}
    assert all(sha(cfg['STUDY_'+k.upper()])==meta[k] for k in ('agent','other','height'))
    a.output.mkdir(parents=True,exist_ok=False)
    src=a.output/'subset.ids'
    src.write_text(''.join(f'{i}\n' for i in ids))
    dest=a.output/'quota.csv'
    subprocess.run([a.exe,folder,src,dest,str(a.jobs),str(a.limit)],env={**env,**cfg},check=True)
    obs=indexed(dest)
    assert set(obs)==set(ids)
    rows=[]
    for i,r in sorted(obs.items()):
        assert all(scores[i][k]==r[k]for k in ('path','steps','n'))
        win=scores[i]['win']
        if win=='1':assert int(r['deps_cut'])==int(r['cut'])==-1
        else:assert int(r['deps_cut'])>=0 and int(r['deps_lag'])>=int(r['lag'])
        rows.append(dict(**r,group=manifest[i]['group'],win=win))
    table=a.output/'ledger.csv'
    write(table,rows)
    result={g:describe([r for r in rows if r['group']==g])for g in labels}
    print(describe(rows),flush=True)
    for g,r in result.items():print(g,r,flush=True)
    info=dict(arm=a.arm,exe=sha(a.exe),results=meta['results'],manifest=meta['manifest'],limit=a.limit,
              jobs=a.jobs,groups=result,ids=sha(src),ledger=sha(table),script=sha(__file__))
    (a.output/'report.json').write_text(json.dumps(info,indent=2,sort_keys=True)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    p.add_argument('arm')
    p.add_argument('--exe',type=Path,default=BASE/'quota-play.exe')
    p.add_argument('--jobs',type=int,default=1)
    p.add_argument('--limit',type=int,default=2048)
    p.add_argument('--groups',default='random,otherrandom')
    p.add_argument('--n',type=int)
    if not __debug__:raise RuntimeError('Run without -O')
    run(p.parse_args())
