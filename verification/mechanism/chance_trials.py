"""Exercise chance_gate on identical independently dealt families. Windows, one solver thread."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import shlex
import subprocess
import sys
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
from experiments import ROOT,HERE,WORK,JOBS,LOCKS,FLAGS,FAMILIES,data,fingerprints,digest,match,initialize,paired,plan48
from chance_gate import Gate,REGIMES

EVENTS=('blind','nodes','advantage','changed','items','gain_bp')


def activate(cfg):
    initialize(cfg)
    match.policy=Gate(cfg,match.policy)


def episode(r):
    stats=match.policy.stats
    stats.clear()
    row=match.episode(r)
    if not match.config.chance_shadow and match.config.chance:
        row.update({'chance_'+k:stats[k] for k in EVENTS})
    return row


def inputs(cfg):
    path=WORK/(cfg.chance_binary+'.dll')
    files=[path,path.with_suffix('.json'),Path(__file__),HERE/'chance_gate.py',HERE/'risk.py',HERE/'chance.cpp',
           ROOT/'verification/joint/incomplete.py']
    return fingerprints(cfg)|{f.relative_to(ROOT).as_posix():digest(f) for f in files}


def parse(label):
    p=argparse.ArgumentParser(add_help=False,allow_abbrev=False)
    p.add_argument('--chance',choices=list(REGIMES))
    p.add_argument('--chance-binary',default='chance1')
    p.add_argument('--chance-shadow',action='store_true')
    p.add_argument('--min-gain',type=float,default=0.)
    p.add_argument('--avg-gain',type=float,default=0.)
    p.add_argument('--begin-hand',type=int,default=3,choices=[2,3,4,5])
    p.add_argument('--after-move',action='store_true')
    p.add_argument('--before-wash',action='store_true')
    p.add_argument('--require-undo',action='store_true')
    p.add_argument('--defer-item',type=float,default=2.)
    extra,other=p.parse_known_args(shlex.split(label))
    cfg=match.parse(other)
    assert not set(vars(cfg))&set(vars(extra))
    vars(cfg).update(vars(extra))
    assert cfg.chance_binary.isalnum() and cfg.name.isalnum() and not cfg.count
    return cfg


def run(a,s):
    cfg=parse(s)
    cfg.dataset=a.dataset
    assert sys.platform=='win32' and __debug__ and JOBS==16 and a.dataset in ('sample','validate')
    assert paired.SIMS==240 and digest(paired.EXE)==paired.MODEL
    assert json.loads((WORK/'checked.json').read_bytes())[a.dataset]['manifest']==LOCKS[a.dataset]
    plan48.sources()
    rows=data(a.dataset)
    out=WORK/'trials'/cfg.name
    out.mkdir(parents=True)
    path=WORK/(cfg.chance_binary+'.json')
    meta=dict(head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
              args=vars(cfg),manifest=LOCKS[a.dataset],files=inputs(cfg),chance=json.loads(path.read_bytes()),
              backend=paired.MODEL,policy=plan48.LOCK,rollouts=paired.SIMS,threads=1,jobs=JOBS,millis=0,
              compiler='Zig 0.15.2',flags=FLAGS,python=sys.version.split()[0])
    (out/'meta.json').write_text(json.dumps(meta,indent=2,sort_keys=True)+'\n',newline='\n')
    start=perf_counter()
    wins=Counter()
    metrics=Counter()
    with ProcessPoolExecutor(JOBS,initializer=activate,initargs=(cfg,)) as pool,(out/'games.csv').open('x',newline='') as f:
        for n,r in enumerate(pool.map(episode,rows),1):
            if n==1:
                w=csv.DictWriter(f,fieldnames=list(r),lineterminator='\n')
                w.writeheader()
            assert int(r['case'])==n-1
            w.writerow(r)
            wins[r['group']]+=r['win']
            for k in EVENTS:metrics[k]+=r.get('chance_'+k,0)
            if not n%560:
                f.flush()
                print(cfg.name,n,[wins[k] for k in FAMILIES],metrics['changed'],round(perf_counter()-start,1),flush=True)
    assert n==len(rows) and inputs(cfg)==meta['files']
    if cfg.chance_shadow or not cfg.chance:
        assert a.reference and digest(out/'games.csv')==digest(WORK/'trials'/a.reference/'games.csv')
    print(cfg.name,digest(out/'games.csv'),metrics,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dataset')
    p.add_argument('configs',nargs='+')
    p.add_argument('--reference')
    a=p.parse_args()
    for x in a.configs:run(a,x)
