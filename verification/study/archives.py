"""Read the numeric archives, check the game-level evidence and replay a
specific exploratory arm. Replays use a separately built executable.
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
from run import BASE, indexed, rows, run, pair, sha, summary
from record import ROOT, check_params

MODELS={'STUDY_AGENT':'agent','STUDY_NET':'model','STUDY_VALUE':'value','STUDY_FACE':'face',
        'STUDY_HEIGHT':'height','STUDY_OTHER':'other','STUDY_THIRD':'third','STUDY_LATER':'later','STUDY_RISK':'risk','STUDY_LINKS':'links',
        'STUDY_READER':'reader','STUDY_SWITCH':'switch','STUDY_PAUSE':'pause','STUDY_BATCH_PLAN':'batch_plan','STUDY_CONTRAST':'contrast',
        'STUDY_EXPOSURE':'exposure','STUDY_SCOUT':'scout','STUDY_ROUTER':'router','STUDY_PIVOT':'pivot'}

def weights():
    catalog={}
    for path in sorted(ROOT.glob('*/weights/**/*.bin')):
        catalog[sha(path)]=path.relative_to(Path.cwd()).as_posix()
    return catalog

def data(folder,meta,k):
    file=meta.get(k+'_file')
    if not file:return []
    raw=gzip.decompress((folder/file).read_bytes())
    if hashlib.sha256(raw).hexdigest()!=meta[k+'_sha256']:raise ValueError(file)
    return list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))

def verify(folder,catalog):
    table=json.loads((folder/'index.json').read_text())
    base=None
    n=0
    for line in rows(folder/'summary.csv'):
        arm=line['arm']
        info=table[arm]
        source=folder/info['build_file']
        assert sha(source)==info['build']
        if info.get('exe'):assert json.loads(source.read_text())['exe']==info['exe']
        assert info['games_sha256']==info['results']
        check_params(info['parameters'])
        for key,kind in MODELS.items():
            if info['parameters'].get(key):
                digest=info.get(kind) or info.get('archived_'+kind)
                assert digest in catalog,(arm,key,digest)
        games=data(folder,info,'games')
        sample={int(g['case']):g for g in games}
        assert len(sample)==len(games)>1 and not any(int(r['invalid']) for r in games)
        assert len(data(folder,info,'events'))==int(line['interventions'])
        if base is None:base=sample
        diff=pair({i:base[i] for i in sample},sample)
        low,high=diff.pop('ci95_pp')
        for key,num in dict(**summary(sample),**diff,lower=low,upper=high).items():
            assert abs(float(line[key])-num)<1.e-9,(arm,key,line[key],num)
        n+=len(games)
    print(folder.name,len(table),'arms',n,'games checked')

def check_reveals(folder,catalog):
    fp=json.loads((folder/'fingerprints.json').read_text())
    assert fp['weight'] in catalog
    report=json.loads((folder/'training.json').read_text())
    assert report['history'][-1]['sha']==fp['weight']
    path=ROOT.parents[1]/'blind'/'results'/'paired-reveal.csv'
    assert sha(path)==fp['reference']
    original=indexed(path)
    raw=gzip.decompress((folder/'reveals.csv.gz').read_bytes())
    assert hashlib.sha256(raw).hexdigest()==fp['games']
    games=list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
    metrics=rows(folder/'metrics.csv')
    categories={'all':('reveals','correct'),'bright':('bright','lit_hit'),'pile':('pile','pile_hit')}
    for subset,(amount,hit) in categories.items():
        group=[r for r in games if r['subset']==subset]
        assert len(group)==len(original) and {int(r['case']) for r in group}==original.keys()
        for r in group:
            old=original[int(r['case'])]
            assert r['checks']==old['checks'] and r['count']==old[amount] and r['original_hit']==old[hit]
    assert len(metrics)==27
    for m in metrics:
        sample=[r for r in games if r['subset']==m['subset']]
        key=m['model']+'_'+m['metric']
        n=sum(int(g['count']) for g in sample)
        assert len(sample)==int(m['games']) and n==int(m['samples'])
        assert sum(int(g['support']) for g in sample)==int(m['support'])
        observed=sum(float(g[key]) for g in sample)
        changes=[float(g[key])-float(g['original_'+m['metric']]) for g in sample]
        delta=sum(changes)/n
        residual=sum((d-int(g['count'])*delta)**2 for d,g in zip(changes,sample))
        radius=1.96*math.sqrt(residual*len(sample)/(len(sample)-1))/n
        for k,v in dict(observed=observed,mean=observed/n,delta=delta,low=delta-radius,high=delta+radius).items():
            assert abs(float(m[k])-v)<1e-8,(key,m['subset'],k,m[k],v)
    print(folder.name,len(original),'boards,',len(metrics),'reveal metrics checked')

def reproduce(folder,arm,build,out,catalog):
    info=json.loads((folder/'index.json').read_text())[arm]
    if info['dataset'] not in ('dev','pilot','hold','inspect','screen16','unstructured','open64'):raise ValueError('exploratory sets only')
    cfg=info['parameters'].copy()
    check_params(cfg)
    jobs=cfg.pop('JOBS')
    for key,kind in MODELS.items():
        if cfg.get(key):cfg[key]=catalog[info.get(kind) or info.get('archived_'+kind)]
    before={int(g['case']):g for g in data(folder,info,'games')}
    dataset=info['dataset']
    if sha(BASE/dataset/'manifest.csv')!=info['manifest']:raise ValueError('unexpected inputs')
    variant=json.loads((folder/info['build_file']).read_text())['variant']
    now=run(out,dataset,variant,sorted(before),build=build,jobs=jobs,**cfg)
    print('vs archived',pair(before,now))

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--replay',nargs=2,metavar=('RESULT_DIRECTORY','ARM'))
    cli.add_argument('--build',default='repro')
    cli.add_argument('--out',default='replayed')
    a=cli.parse_args()
    catalog=weights()
    if a.replay:reproduce(ROOT/a.replay[0],a.replay[1],a.build,a.out,catalog)
    else:
        for folder in sorted(ROOT.iterdir()):
            if folder.name=='39-eligibility' and (folder/'settings.json').is_file():
                from threshold import verify as verify_threshold
                verify_threshold(folder)
            if (folder/'phone.csv').is_file():
                from screens import verify as verify_screens
                verify_screens(folder)
            if (folder/'estimates.csv').is_file():
                from estimates import verify as verify_estimates
                verify_estimates(folder)
            if (folder/'reveals.csv.gz').is_file():check_reveals(folder,catalog)
            if (folder/'pixel.json').is_file():
                from pixel_results import verify as verify_pixels
                verify_pixels(folder,catalog)
            if (folder/'index.json').is_file() and (folder/'summary.csv').is_file():
                verify(folder,catalog)
