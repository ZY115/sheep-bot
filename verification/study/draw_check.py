"""Measure what a higher predicted first-clear probability buys in practice."""
import os
from pathlib import Path
from collections import Counter
import json
import subprocess
import argparse
from record import BASE,readset,indexed,sha,write


def run(a):
    _,meta,orig=readset(a.old)
    _,info,new=readset(a.new)
    assert info['manifest']==meta['manifest'] and info['dataset'] in ('screen16','open64')
    assert orig.keys()==new.keys()
    c={k:v for k,v in info['parameters'].items() if k.startswith('STUDY_')}
    anchor={k:v for k,v in meta['parameters'].items() if k.startswith('STUDY_')}
    assert {k:v for k,v in c.items() if not k.startswith('STUDY_DRAW')}==anchor
    keep=[i for i in sorted(orig) if orig[i]['path']!=new[i]['path']]
    for name in ('agent','height','other'):
        assert meta[name]==info[name]==sha(c['STUDY_'+name.upper()])
    assert keep
    src=BASE/info['dataset']
    cases=indexed(src/'manifest.csv')
    for i in keep:assert sha(src/f'{i}.txt')==cases[i]['sha256']
    a.out.mkdir(exist_ok=False)
    ids=a.out/'changed.ids'
    ids.write_text(''.join(f'{i}\n' for i in keep))
    out=a.out/'checked.csv'
    env={k:v for k,v in os.environ.items() if not k.startswith('STUDY_')}
    env.update({k:str(v) for k,v in c.items()})
    subprocess.run([a.exe,src,ids,out,str(a.jobs)],env=env,check=True)
    checked=indexed(out)
    assert set(checked)==set(keep)
    records=[]
    for i,d in checked.items():
        for tag,arm in (('old',orig),('new',new)):
            for k in ['steps','path']:assert d[tag+'_'+k]==arm[i][k]
            assert int(d[tag+'_mass'])<=int(d['denominator'])
            assert bool(int(d[tag+'_first'])) or not int(arm[i]['win'])
        assert int(d['old_mass'])<int(d['new_mass'])
        records.append(dict(**d,group=cases[i]['group'],change=int(new[i]['win'])-int(orig[i]['win'])))
    write(a.out/'pairs.csv',records)
    cfg=dict(old=a.old,new=a.new,manifest=info['manifest'],exe=sha(a.exe),jobs=a.jobs,
             old_out=meta['results'],new_out=info['results'],pairs=sha(a.out/'pairs.csv'))
    (a.out/'args.json').write_text(json.dumps(cfg,indent=2)+'\n')
    print('win difference',Counter(d['change'] for d in records))
    for k in ('first','second','fresh','repeat'):
        print(k,Counter((int(d['old_'+k])>0,int(d['new_'+k])>0) for d in records))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--old',default='screen-q/slack6500u50z0d')
    p.add_argument('--new',default='screen-u/draw1f0m0b3')
    p.add_argument('--exe',type=Path,default=BASE/'draw-check.exe')
    p.add_argument('--jobs',type=int,default=2)
    run(p.parse_args())
