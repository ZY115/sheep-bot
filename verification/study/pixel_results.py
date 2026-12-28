"""Archive numeric image-control diagnostics and validate them without private logs."""
from collections import Counter
import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
from record import BASE,ROOT,pack,sha,write,rows,shutil


def save(name,job,build,scan=None):
    folder=ROOT/name
    folder.mkdir(exist_ok=False)
    out=BASE/job
    checks=rows(out/'checked.csv')
    builds=BASE/build
    exe=builds/'observe.exe'
    source=ROOT.parents[1]/'blind'/'round234.json'
    import decider
    policies={}
    roles={}
    for r in checks:
        log=json.loads((BASE/(r['name']+'.json')).read_text(encoding='utf8'))
        assert log['exe']==sha(exe) and log['source']==sha(source)
        assert log['path']==r['path'] and log['accepted']==int(r['accepted'])
        cfg=decider.parameters(r['policy'])
        assert log['weights']=={k:sha(v)for k,v in cfg.items() if v.endswith('.bin')}
        policies[r['policy']]=dict(cfg=cfg,weights=log['weights'])
        roles[r['name']]=log.get('layer_options',{})
    write(folder/'checked.csv',checks)
    if (out/'diagnostic/cases.csv').exists():
        write(folder/'boundaries.csv',sorted(rows(out/'diagnostic/cases.csv'),key=lambda d:int(d['case'])))
    shutil.copyfile(builds/'observe.json',folder/'observe.json')
    if scan:
        pack(BASE/scan,folder/'layers.csv.gz')
    import cv2,numpy,PIL
    common=ROOT.parents[2]
    files=['vision.py','player.py','solver/__init__.py','fakegame.py','verification/study/device.py',
           'verification/study/visibility.py','verification/study/pixels.py','verification/study/pixel_audit.py',
           'verification/study/scan_layers.py','verification/study/check_visibility.py']
    info=dict(fixture=sha(source),exe=sha(exe),judge=sha(BASE/'judge52.exe'),arm=policies,options=roles,
              versions=dict(cv2=cv2.__version__,numpy=numpy.__version__,pillow=PIL.__version__),
              code={p:sha(common/p) for p in files if (common/p).is_file()},
              files={p.name:sha(p) for p in folder.iterdir() if p.is_file()})
    if scan:info.update(frames=dict(dataset='dev',games=320,stride=20,manifest=sha(BASE/'dev/manifest.csv')))
    (folder/'pixel.json').write_text(json.dumps(info,indent=2,sort_keys=True)+'\n')


def verify(folder,catalog):
    info=json.loads((folder/'pixel.json').read_text())
    assert info['fixture']==sha(ROOT.parents[1]/'blind'/'round234.json')
    assert info['exe']==json.loads((folder/'observe.json').read_text())['exe']
    for filename,digest in info['files'].items():assert sha(folder/filename)==digest
    for policy,settings in info['arm'].items():
        assert all(k.startswith('STUDY_') for k in settings['cfg'])
        for k,h in settings['weights'].items():
            assert settings['cfg'][k].endswith('.bin') and h in catalog,(k,h)
    bounds=folder/'boundaries.csv'
    failed={r['case']:r for r in rows(bounds)} if bounds.exists()else {}
    checks=rows(folder/'checked.csv')
    for r in checks:
        assert r['policy'] in info['arm'] and r['name'] in info['options']
        assert r['verified']=='1' and r['synchronized']=='True'
        assert int(r['steps'])==int(r['accepted'])==234-int(r['remaining'])
        assert r['steps']==str(int(r['clicks'])-int(r['misses']))
        assert int(r['errors'])+int(r['lost'])==int(r['remaining_errors'])+int(r['gained'])
        assert int(r['searches'])==len(r['search_at'].split())
        assert (r['result']=='won')==(r['device']=='won')==(r['remaining']==r['bar']=='0')
        if r['result']!='won':
            d=failed.pop(r['case'])
            assert r['steps']==d['steps'] and 0<=int(d['lo'])<int(d['hi'])<=int(r['steps'])+1
    assert not failed
    if 'frames' in info:
        n=info['frames']['games']
        data=gzip.decompress((folder/'layers.csv.gz').read_bytes()).decode('utf8')
        sample=list(csv.DictReader(io.StringIO(data)))
        assert {int(d['case'])for d in sample}==set(range(n))
        counts=Counter()
        for d in sample:
            assert int(d['after'])%info['frames']['stride']==0
            assert int(d['errors'])+int(d['lost'])==int(d['remaining'])+int(d['gained'])
            assert int(d['mapped'])<=int(d['dim']) and int(d['bright_matches'])<=int(d['free'])
            counts.update({k:int(v) for k,v in d.items() if k not in ('case','group','after')})
        print(folder.name,len(sample),'frames',dict(counts))
    print(folder.name,len(checks),'offline synthetic phone traces checked')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder')
    p.add_argument('--save',nargs=2,metavar=('CHECKS','BUILD'))
    p.add_argument('--scan')
    a=p.parse_args()
    if a.save:save(a.folder,*a.save,a.scan)
    from archives import weights
    verify(ROOT/a.folder,weights())
