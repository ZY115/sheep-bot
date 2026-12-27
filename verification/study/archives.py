"""Read the numeric archives, check the game-level evidence and replay a
specific exploratory arm. Replays use a separately built executable.
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
from run import BASE, indexed, rows, run, pair, sha, summary
from record import ROOT, check_params

MODELS={'STUDY_AGENT':'agent','STUDY_NET':'model','STUDY_VALUE':'value','STUDY_FACE':'face'}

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

def reproduce(folder,arm,build,out,catalog):
    info=json.loads((folder/'index.json').read_text())[arm]
    if info['dataset'] not in ('dev','pilot','hold'):raise ValueError('exploratory sets only')
    cfg=info['parameters'].copy()
    check_params(cfg)
    jobs=cfg.pop('JOBS')
    for key,kind in MODELS.items():
        if cfg.get(key):cfg[key]=catalog[info.get(kind) or info.get('archived_'+kind)]
    before={int(g['case']):g for g in data(folder,info,'games')}
    dataset=info['dataset']
    if sha(BASE/dataset/'manifest.csv')!=info['manifest']:raise ValueError('unexpected inputs')
    now=run(out,dataset,'agent',sorted(before),build=build,jobs=jobs,**cfg)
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
            if (folder/'index.json').is_file() and (folder/'summary.csv').is_file():
                verify(folder,catalog)
