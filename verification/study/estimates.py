"""Store the offline timing proxy separately from controller and solver times."""
import argparse
import json
from pathlib import Path
from meter import stats
from record import ROOT,pack,write,check_params
from run import BASE,indexed,sha

def archive(name,inputs):
    results=[]
    dest=ROOT/name
    dest.mkdir(exist_ok=False)
    for which in inputs:
        study=BASE/which
        detail=json.loads((study/'meta.json').read_text())
        assert detail['manifest']==sha(BASE/detail['dataset']/'manifest.csv')
        for arm,entry in detail['results'].items():
            check_params(entry['params'])
            path=study/(arm+'.csv')
            assert entry['sha']==sha(path)
            assert stats(path)==entry['stats']
            d=dict(series=which,arm=arm,**entry['stats'])
            if arm.endswith(('o3','o4')) and arm[:-2] in detail['results']:
                parent=indexed(study/(arm[:-2]+'.csv'))
                rows=indexed(path)
                assert parent.keys()==rows.keys()
                for k in ('steps','looks','win'):
                    assert all(r[k]==parent[i][k] for i,r in rows.items())
                d['compare']=arm[:-2]
                d['reordered']=sum(r['path']!=parent[i]['path'] for i,r in rows.items())
                pack(path,dest/(which+'-'+arm+'.csv.gz'))
                base=dest/(which+'-'+arm[:-2]+'.csv.gz')
                if not base.exists():pack(study/(arm[:-2]+'.csv'),base)
            else:
                d['compare']=''
                d['reordered']=''
            results.append(d)
        (dest/(which+'.json')).write_text(json.dumps(detail,indent=2)+'\n')
    write(dest/'estimates.csv',results)
    print(name,len(results),'timing estimates,',sum(bool(d['compare']) for d in results),'matched schedules')


def verify(folder):
    from tempfile import TemporaryDirectory
    import gzip
    import csv
    specs={p.stem:json.loads(p.read_text()) for p in folder.glob('pace*.json')}
    with (folder/'estimates.csv').open(newline='') as f:summary=list(csv.DictReader(f))
    assert len(summary)==sum(len(cfg['results']) for cfg in specs.values())
    schedules=0
    with TemporaryDirectory() as scratch:
        def extract(series,arm):
            entry=specs[series]['results'][arm]
            name=series+'-'+arm+'.csv'
            dst=Path(scratch)/name
            dst.write_bytes(gzip.decompress((folder/(name+'.gz')).read_bytes()))
            assert entry['sha']==sha(dst)
            assert stats(dst)==entry['stats']
            return indexed(dst)
        for d in summary:
            arm=d['arm'];series=d['series']
            cfg=specs[series]['results'][arm]
            assert all(str(v)==d[k] for k,v in cfg['stats'].items())
            if not d['compare']:continue
            x,y=extract(series,d['compare']),extract(series,arm)
            assert x.keys()==y.keys()
            assert all(r[k]==x[i][k] for i,r in y.items() for k in ('steps','looks','win'))
            assert sum(r['path']!=x[i]['path'] for i,r in y.items())==int(d['reordered'])
            schedules+=len(x)
    print(folder.name,len(summary),'estimates,',schedules,'timing pairs checked')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('inputs',nargs='*')
    a=p.parse_args()
    if a.inputs:archive(a.name,a.inputs)
    verify(ROOT/a.name)
