"""Windows simulation data. The judge alone opens a deck, and policies only see observations."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE.parent/'joint'))
from joint_data import paired, LEVELS, GENERATOR, GROUPS, make_set, sha, public, BITS
from visibility import repair
import solver
import plan48

WORK=ROOT/'out/foresight'
SETS={'pilot':(1835000000,1600), 'train':(1835100000,19200), 'select':(1835200000,3200),
      'test':(1835300000,6400), 'second':(1835400000,6400)}
FLAGS=['c++','-target','x86_64-windows-gnu','-mcpu=x86_64_v3','-std=c++20','-O3',
       '-fno-sanitize=all','-s','-ffast-math']
JOBS=16


def rows(folder):
    with (folder/'manifest.csv').open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def prepare(names):
    assert __debug__ and sys.platform=='win32' and sha(LEVELS)==GENERATOR
    assert len(GROUPS)==10
    WORK.mkdir(exist_ok=True,parents=True)
    seeds=set()
    seen=set()
    for base in ('study','joint','items'):
        for path in (ROOT/'out'/base).glob('*/manifest.csv'):
            for row in rows(path.parent):
                if 'seed' in row:seeds.add(row['seed'])
                if 'sha256' in row:seen.add(row['sha256'])
    for name,(start,n) in SETS.items():
        dest=WORK/name
        if not dest.exists():
            if name not in names:continue
            make_set(dest,ROOT,start,n//10,GROUPS,LEVELS)
        data=rows(dest)
        assert len(data)==n and {int(r['seed']) for r in data}==set(range(start,start+n))
        for i,r in enumerate(data):
            assert r['seed'] not in seeds and r['sha256'] not in seen and i==int(r['case'])
            if name in names:assert sha(dest/(r['case']+'.txt'))==r['sha256']
            seeds.add(r['seed']);seen.add(r['sha256'])
        print(name,n,sha(dest/'manifest.csv'),flush=True)


def board(row,dataset):
    path=WORK/dataset/(row['case']+'.txt')
    content=path.read_bytes()
    assert sha256(content).hexdigest()==row['sha256']
    cards=[tuple(map(int,line.split())) for line in content.splitlines()]
    assert len(cards)==int(row['n'])
    return paired.Board(cards,92702175301+int(row['sha256'][:14],16))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('sets',nargs='+',choices=SETS)
    prepare(p.parse_args().sets)
