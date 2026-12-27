"""Diagnose a preference for the same face with more recognized dependents."""
from pathlib import Path
import argparse
import os
import json
import subprocess
from record import BASE,readset,indexed,sha,write


def compare(base,arm,exe,folder,jobs):
    _,before,old=readset(base)
    _,after,new=readset(arm)
    assert before['dataset']==after['dataset'] and before['dataset'] in ('pilot','screen16','dev')
    assert before['manifest']==after['manifest'] and before['exe']==after['exe'] and old.keys()==new.keys()
    omit={'STUDY_EXTRA_COVERS','STUDY_COVER_CONDITIONS','STUDY_COVER_RATIO','STUDY_COVER_FROM'}
    assert {k:v for k,v in after['parameters'].items() if k not in omit}==before['parameters']
    cfg={k:str(v)for k,v in after['parameters'].items()if k.startswith('STUDY_')}
    assert all(before[k]==after[k]==sha(cfg['STUDY_'+k.upper()]) for k in ('agent','height','other'))
    ids=[i for i in sorted(old)if old[i]['path']!=new[i]['path']]
    assert all(old[i]['win']==new[i]['win']for i in old.keys()-set(ids))
    src=BASE/before['dataset']
    cases=indexed(src/'manifest.csv')
    assert all(sha(src/f'{i}.txt')==cases[i]['sha256'] for i in ids)
    folder.mkdir(parents=True,exist_ok=False)
    assert ids
    key=folder/'list.ids'
    key.write_text(''.join(f'{i}\n'for i in ids))
    dest=folder/'checked.csv'
    env={k:v for k,v in os.environ.items()if not k.startswith('STUDY_')}
    subprocess.run([exe,src,key,dest,str(jobs)],env={**env,**cfg},check=True)
    data=indexed(dest)
    assert set(data)==set(ids)
    out=[]
    for i,r in data.items():
        for name,d in (('old',old),('new',new)):
            assert all(r[name+'_'+k]==d[i][k] for k in ('path','steps'))
        assert int(r['common'])<=min(int(r['old_under']),int(r['new_under']))
        assert int(r['forward'])==int(r['common']==r['old_under'])
        assert int(r['reverse'])==int(r['common']==r['new_under'])
        if old[i]['win']==r['forward']=='1':assert r['old_to_new']=='1'
        if new[i]['win']==r['reverse']=='1':assert r['new_to_old']=='1'
        out.append(dict(**r,group=cases[i]['group'],old_win=old[i]['win'],new_win=new[i]['win'],
                        change=int(new[i]['win'])-int(old[i]['win'])))
    write(folder/'pairs.csv',out)
    totals=dict(rows=len(ids),original=len(old),rejoined=sum(int(d['reunion'])>0 for d in out))
    for tag in ('forward','reverse','old_to_new','new_to_old'):
        totals[tag]=sum(int(d[tag])for d in out)
    for label,sign,field in [('gain',1,'new_to_old'),('loss',-1,'old_to_new')]:
        sample=[r for r in out if r['change']==sign]
        totals[label]=dict(n=len(sample),swappable=sum(int(r[field])for r in sample),
                           dominance=sum(int(r['forward'])for r in sample))
    print(arm,totals,flush=True)
    meta=dict(base=base,arm=arm,manifest=before['manifest'],exe=sha(exe),jobs=jobs,
              old=before['results'],new=after['results'],pairs=sha(folder/'pairs.csv'),totals=totals)
    (folder/'report.json').write_text(json.dumps(meta,sort_keys=True,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    p.add_argument('base')
    p.add_argument('new',nargs='+')
    p.add_argument('--exe',type=Path,default=BASE/'check-exchange-paths.exe')
    p.add_argument('--jobs',type=int,default=1)
    a=p.parse_args()
    for name in a.new:
        compare(a.base,name,a.exe,a.output/name.split('/')[-1],a.jobs)
