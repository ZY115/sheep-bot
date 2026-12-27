"""Archive numeric offline results, not board truth, captures, or personal data."""
from pathlib import Path
import argparse
import csv
import gzip
import json
import math
import shutil
from run import BASE, indexed, pair, rows, sha, summary
from rounds import by_group

ROOT=Path(__file__).resolve().parent/'results'

def pack(src,dst):
    dst.write_bytes(gzip.compress(src.read_bytes(),compresslevel=9,mtime=0))
    assert gzip.decompress(dst.read_bytes())==src.read_bytes()

def write(path,records):
    with path.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)

def check_params(opts):
    for k,v in opts.items():
        if str(v).startswith(('out/study/','verification/study/','solver/')) and '..' not in str(v):
            continue
        if k.replace('_','').isalnum() and str(v).lstrip('-').isdigit():continue
        raise ValueError((k,v))

def include_models(name,runs=()):
    """Keep each exported coefficient file once. Never load PyTorch pickles."""
    dest=ROOT/name
    catalog={sha(p):p for p in sorted(ROOT.glob('*/weights/**/*.bin'))}
    refs={}
    idx=json.loads((dest/'index.json').read_text())
    for m in idx.values():
        for key in ['STUDY_AGENT','STUDY_VALUE','STUDY_NET','STUDY_FACE','STUDY_HEIGHT','STUDY_OTHER',
                    'STUDY_THIRD','STUDY_LATER','STUDY_RISK','STUDY_LINKS','STUDY_READER','STUDY_SWITCH','STUDY_PAUSE','STUDY_BATCH_PLAN','STUDY_CONTRAST',
                    'STUDY_EXPOSURE','STUDY_SCOUT','STUDY_ROUTER','STUDY_PIVOT']:
            if key not in m['parameters']:continue
            src=Path(m['parameters'][key])
            if not src.is_file() or src.suffix!='.bin':raise ValueError(src)
            digest=sha(src)
            if digest not in catalog:
                target=dest/'weights'/src.relative_to(BASE)
                target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(src,target)
                assert sha(target)==digest
                catalog[digest]=target
            refs[src.as_posix()]={'file':catalog[digest].relative_to(ROOT).as_posix(),'sha256':digest}
    (dest/'coefficients.json').write_text(json.dumps(refs,sort_keys=True,indent=2)+'\n')
    for run in runs:
        for which in ('args','report'):
            p=BASE/run/(which+'.json')
            if p.is_file():shutil.copyfile(p,dest/(run+'-'+which+'.json'))

def readset(name):
    f=BASE/name
    m=json.loads((f/'meta.json').read_text())
    cases=indexed(f/'games.csv')
    assert sha(f/'games.csv')==m['results']
    assert sha(BASE/m['dataset']/'manifest.csv')==m['manifest']
    assert not any(int(r['invalid']) for r in cases.values())
    check_params(m['parameters'])
    return f,m,cases

def archive(name,ref,arms):
    dest=ROOT/name
    dest.mkdir(parents=True,exist_ok=False)
    folders=[BASE/'build',*BASE.glob('v[0-9]*')]
    configs={sha(q):q for d in folders if d.is_dir() for q in d.glob('*.json')}
    base=readset(ref)
    metrics=[]
    groups=[]
    index={}
    for what in dict.fromkeys([ref,*arms]):
        folder,m,data=readset(what)
        if m['manifest']!=base[1]['manifest']:raise ValueError('mixed dataset')
        matched={i:base[2][i] for i in data}
        if len(data)<2:raise ValueError('too few games')
        comp=pair(matched,data)
        low,high=comp.pop('ci95_pp')
        statistics=summary(data)
        tag=what.replace('/','_')
        events=rows(folder/'events.csv')
        assert len(events)==statistics['interventions']
        def total(col):return sum(int(r[col]) for r in data.values())
        dist=[int(e['next_clear']) for e in events]
        metrics.append(dict(arm=what,**statistics,**comp,lower=low,upper=high,illegal=total('invalid'),
                            reviews=total('review'),changes=total('change'),matched_wins=summary(matched)['wins'],
                            clear_by_3=sum(1<=i<=3 for i in dist),no_next_clear=sum(i<=0 for i in dist)))
        for g,n in by_group(m['dataset'],data).items():
            lookup=indexed(BASE/m['dataset']/'manifest.csv')
            keys=[i for i in data if lookup[i]['group']==g]
            if not keys:continue
            a={i:matched[i] for i in keys}
            b={i:data[i] for i in keys}
            plus=sum(int(b[i]['win'])>int(a[i]['win']) for i in keys)
            minus=sum(int(b[i]['win'])<int(a[i]['win']) for i in keys)
            groups.append(dict(arm=what,group=g,reference=summary(a)['wins'],**summary(b),gained=plus,lost=minus))
        signature=configs[m['build']]
        config=json.loads(signature.read_text())
        assert sha(signature.with_suffix('.exe'))==config['exe']
        if 'exe' in m:assert m['exe']==config['exe']
        signature_name=signature.parent.name+'-'+signature.name
        shutil.copyfile(signature,dest/signature_name)
        m['build_file']=signature_name
        for key,opt,default in [('agent','STUDY_AGENT',None),('model','STUDY_NET','solver/blind.bin'),
                                ('value','STUDY_VALUE',None),('face','STUDY_FACE',None),
                                ('height','STUDY_HEIGHT',None),('other','STUDY_OTHER',None),
                                ('third','STUDY_THIRD',None),('later','STUDY_LATER',None),('risk','STUDY_RISK',None),('links','STUDY_LINKS',None),
                                ('reader','STUDY_READER',None),('switch','STUDY_SWITCH',None),
                                ('pause','STUDY_PAUSE',None),('batch_plan','STUDY_BATCH_PLAN',None),('contrast','STUDY_CONTRAST',None),
                                ('exposure','STUDY_EXPOSURE',None),('scout','STUDY_SCOUT',None),
                                ('router','STUDY_ROUTER',None),('pivot','STUDY_PIVOT',None)]:
            path=m['parameters'].get(opt,default)
            if not path:continue
            if key in m:assert sha(path)==m[key]
            else:m['archived_'+key]=sha(path)
        for key in ['games','events']:
            if key=='events' and not events:continue
            src=folder/(key+'.csv')
            if key=='events':assert set(events[0])=={'case','after','next_clear'}
            out=dest/(tag+'-'+key+'.csv.gz')
            pack(src,out)
            m[key+'_file']=out.name
            m[key+'_sha256']=sha(src)
        index[what]=m
    write(dest/'summary.csv',metrics)
    write(dest/'groups.csv',groups)
    (dest/'index.json').write_text(json.dumps(index,indent=2,sort_keys=True)+'\n',encoding='utf8')
    print('Archived',len(arms)+1,'arms',sum(r['n'] for r in metrics),'games')
    for row in metrics:print(row['arm'],row['wins'],row['gained'],row['lost'],row['visits'])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out')
    p.add_argument('reference')
    p.add_argument('arms',nargs='+')
    a=p.parse_args()
    archive(a.out,a.reference,a.arms)
