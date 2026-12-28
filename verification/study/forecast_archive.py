"""Keep anonymized per-policy/game sums and verify the clustered contrasts."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import shutil
from collections import Counter,defaultdict
from pathlib import Path
from run import BASE,rows,sha
from record import ROOT,pack
from confirm_reveal import WEIGHT,EXECUTABLE,INPUT
from forecast_report import ratio_diff,MATCHKEYS,SUMKEYS

DEST=ROOT/'32-forecasts'
SETS=('dev','pilot','pressure-dev','pressure-test')
HANDLE='reader4-8-'


def fetch(path):
    b=gzip.decompress(path.read_bytes())
    return hashlib.sha256(b).hexdigest(),list(csv.DictReader(io.StringIO(b.decode('utf-8-sig'))))


def save():
    DEST.mkdir(exist_ok=False)
    meta=json.loads((BASE/'pilot24/vs16000n3/meta.json').read_text())
    assert sha(BASE/'reader4/symbol-8.bin')==WEIGHT and sha(BASE/'forecast2.exe')==EXECUTABLE
    tag=DEST/'weights/reader4'
    tag.mkdir(parents=True)
    shutil.copyfile(BASE/'reader4/symbol-8.bin',tag/'symbol-8.bin')
    for name in SETS:
        handle=HANDLE+name
        for suffix in ('.json','.diff.csv','.totals.csv','.csv.gz'):
            shutil.copyfile(BASE/'prequential'/(handle+suffix),DEST/(handle+suffix))
        pack(BASE/name/'manifest.csv',DEST/(name+'-manifest.csv.gz'))
        if name.startswith('pressure-'):
            q=BASE/name.replace('pressure-','replica-')
            assert sha(q/'manifest.csv')==sha(BASE/name/'manifest.csv')
            assert sha(q/'panels.csv')==sha(BASE/name/'panels.csv')
            shutil.copyfile(q/'definition.json',DEST/(name+'-definition.json'))
            pack(q/'panels.csv',DEST/(name+'-panels.csv.gz'))
    for kind in ('args','report','checked'):
        shutil.copyfile(BASE/'reader4'/(kind+'.json'),DEST/('reader4-'+kind+'.json'))
    details=dict(teacher=meta,reader=WEIGHT,forecast=EXECUTABLE,manifest=INPUT,
                 train_exe=sha(BASE/'teach.exe'),check_exe=sha(BASE/'check-symbols.exe'))
    (DEST/'conditions.json').write_text(json.dumps(details,indent=2,sort_keys=True)+'\n')


def verify(name):
    handle=HANDLE+name
    config=json.loads((DEST/(handle+'.json')).read_text())
    digest,manifest=fetch(DEST/(name+'-manifest.csv.gz'))
    assert digest==config['manifest'] and config['dataset']==name
    if name=='pressure-test':assert digest==INPUT
    lookup={int(m['case']):m for m in manifest}
    assert len(lookup)==len(manifest)
    digest,data=fetch(DEST/(handle+'.csv.gz'))
    assert digest==config['table']
    seen=defaultdict(dict)
    totals=defaultdict(Counter)
    buckets=defaultdict(list)
    for i,m in lookup.items():
        buckets['total'].append(i)
        buckets['group_'+m['group']].append(i)
        if 'panel' in m:
            for k in ('shape','noise'):buckets[k+'_'+m[k]].append(i)
    for row in data:
        i=int(row['case'])
        model=row['model']
        assert i in lookup and i not in seen[model]
        z={k:float(row[k]) for k in SUMKEYS}
        assert z['win']==int(z['steps']==int(lookup[i]['n']))
        assert z['found']<=z['available']<=z['queries']
        seen[model][i]=z
    assert len(seen)>=15
    for model,sample in seen.items():
        assert sample.keys()==lookup.keys()
        for i,y in sample.items():
            assert all(y[k]==seen['existing'][i][k] for k in MATCHKEYS)
        for g,cases in buckets.items():
            for i in cases:totals[g,model].update(sample[i])
    saved=rows(DEST/(handle+'.totals.csv'))
    assert len(totals)==len(saved)
    for row in saved:
        total=totals.pop((row['group'],row['model']))
        assert int(row['cases'])==len(buckets[row['group']])
        assert all(abs(total[k]-float(row[k]))<1.e-7 for k in SUMKEYS)
    for row in rows(DEST/(handle+'.diff.csv')):
        model,ref,outcome,key=(row[k] for k in ('model','ref','outcome','denominator'))
        diff=defaultdict(lambda:[0.,0.])
        for i in buckets[row['group']]:
            cluster=lookup[i].get('panel',i)
            record=diff[cluster]
            record[0]+=seen[model][i][outcome]-seen[ref][i][outcome]
            record[1]+=seen[model][i][key]
        assert len(diff)==int(row['clusters'])
        assert sum(r[1] for r in diff.values())==float(row['count'])
        for k,a in zip(('delta','low','high'),ratio_diff(diff)):
            assert (row[k]=='' if a=='' else abs(a-float(row[k]))<1.e-8)
    print(name,len(manifest),len(seen),int(sum(q['all_n'] for q in seen['existing'].values())),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--save',action='store_true')
    a=p.parse_args()
    if a.save:save()
    assert sha(DEST/'weights/reader4/symbol-8.bin')==WEIGHT
    for dataset in SETS:verify(dataset)
