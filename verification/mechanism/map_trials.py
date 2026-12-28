"""Offline same-shape replay. Check the map-blind binary before measuring optional hints."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
import json
from pathlib import Path
import shlex
import subprocess
import sys
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
from experiments import (ROOT,HERE,WORK,JOBS,LOCKS,FLAGS,FAMILIES,data,fingerprints,digest,match,
                         initialize,paired,plan48)


def boot(cfg,exe,hashes):
    global previous
    previous = hashes
    initialize(cfg)
    paired.EXE = exe


def run_episode(r):
    cfg = match.config
    paired.ENV.pop('SHEEP_MAP_HINT',None)
    if cfg.geo_mode:
        # Cases and digests are handled by the benchmark only. The policy is handed
        # a sequence of xyz triples from an earlier independent game, no IDs or labels.
        i = int(r['shape'])
        buf = (WORK/cfg.dataset/'previous'/f'{i}.txt').read_bytes()
        assert sha256(buf).hexdigest()==previous[i]
        v = list(map(int,buf.split()))
        assert len(v)==1+v[0]*3 and v[0]<=320
        paired.ENV['SHEEP_MAP_HINT'] = f'{cfg.geo_mode} {cfg.geo_gain} '+buf.decode('ascii')
    return match.episode(r)


def sources(cfg):
    return fingerprints(cfg)|{f.relative_to(ROOT).as_posix():digest(f) for f in
                               [Path(__file__),HERE/'maphint.hpp',HERE/'compile_prior.py',HERE/'harvest.py']}


def main(a):
    assert sys.platform=='win32' and __debug__ and JOBS==16
    assert paired.SIMS==240 and digest(paired.EXE)==paired.MODEL
    assert a.binary.isalnum() and a.dataset in ('sample','validate')
    plan48.sources()
    exe = WORK/(a.binary+'.exe')
    build = json.loads(exe.with_suffix('.json').read_bytes())
    assert build['source']==digest(HERE/'maphint.hpp') and build['program']==digest(exe)
    assert build['base']==plan48.INPUTS and build['injector']==digest(HERE/'compile_prior.py')
    prior = WORK/a.dataset/'previous'/'info.json'
    masks = json.loads(prior.read_bytes())
    assert masks['geometry_only'] and masks['dataset']==LOCKS[a.dataset]
    assert masks['script']==digest(HERE/'harvest.py')
    items = data(a.dataset)
    for s in a.candidates:
        name,mode,gain,recipe = s.split(',',3)
        assert name.isalnum() and 0<=int(mode)<=15 and abs(float(gain))<=4
        cfg = match.parse([name,*shlex.split(recipe)])
        assert not cfg.count
        cfg.dataset,cfg.geo_mode,cfg.geo_gain = a.dataset,int(mode),float(gain)
        dest = WORK/'trials'/name
        dest.mkdir(parents=True)
        meta = dict(head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                    args=vars(cfg),manifest=LOCKS[a.dataset],files=sources(cfg),
                    prior=digest(prior),build=build,backend=build['program'],policy=plan48.LOCK,
                    rollouts=paired.SIMS,threads=1,jobs=JOBS,millis=0,
                    compiler='Zig 0.15.2',flags=FLAGS,python=sys.version.split()[0])
        (dest/'meta.json').write_text(json.dumps(meta,sort_keys=True,indent=2)+'\n',newline='\n')
        start = perf_counter()
        wins = Counter()
        with ProcessPoolExecutor(JOBS,initializer=boot,initargs=(cfg,exe,masks['hashes'])) as pool, (dest/'games.csv').open('x',newline='') as f:
            for n,r in enumerate(pool.map(run_episode,items),1):
                if n==1:
                    w = csv.DictWriter(f,fieldnames=list(r),lineterminator='\n')
                    w.writeheader()
                assert int(r['case'])==n-1
                w.writerow(r)
                wins[r['group']]+=r['win']
                if not n%560:
                    f.flush()
                    print(name,n,[wins[k] for k in FAMILIES],round(perf_counter()-start,1),flush=True)
        assert n==len(items) and sources(cfg)==meta['files']
        if not cfg.geo_mode and a.reference:
            assert digest(dest/'games.csv')==digest(WORK/'trials'/a.reference/'games.csv'), 'map-disabled drift'
        print(name,digest(dest/'games.csv'),flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('dataset')
    p.add_argument('candidates',nargs='+')
    p.add_argument('--binary',default='map1')
    p.add_argument('--reference')
    main(p.parse_args())
