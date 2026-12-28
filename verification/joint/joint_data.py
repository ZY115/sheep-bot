"""Nonoverlapping Windows-only synthetic decks and public observation encoder."""
import csv
from pathlib import Path
import sys
from array import array

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT/'verification/items'),str(ROOT),str(ROOT/'verification')]
import paired
from prepare import LEVELS, GENERATOR, GROUPS, make_set, sha

WORK=ROOT/'out/joint'
SETS={'train':(1822010000,3200),'dev':(1822020000,320),'check':(1822030000,1600)}
M,U,S,R=1,2,4,8
BITS={'移出':M,'撤回':U,'洗牌':S,'复活':R}


def rows(folder):
    return list(csv.DictReader((folder/'manifest.csv').read_text(encoding='utf-8-sig').splitlines()))


def prepare():
    assert sys.platform=='win32' and sha(LEVELS)==GENERATOR
    seeds,hashes=set(),set()
    for root in [ROOT/'out/study',ROOT/'out/items']:
        for path in root.glob('*/manifest.csv'):
            for r in rows(path.parent):
                if 'seed' in r:seeds.add(r['seed'])
                if 'sha256' in r:hashes.add(r['sha256'])
    for name,(seed,count) in SETS.items():
        dest=WORK/name
        if not dest.exists():
            make_set(dest,ROOT,seed,count//len(GROUPS),GROUPS,LEVELS)
        batch=rows(dest)
        assert len(batch)==count and {int(r['seed']) for r in batch}==set(range(seed,seed+count))
        for i,r in enumerate(batch):
            assert int(r['case'])==i and r['seed'] not in seeds and r['sha256'] not in hashes
            assert sha(dest/(r['case']+'.txt'))==r['sha256']
            seeds.add(r['seed'])
            hashes.add(r['sha256'])
        print(name,count,sha(dest/'manifest.csv'),flush=True)


def public(s,stock):
    """Information available to the policy only. No case number, seed, group or board ID."""
    last=s.past[s.last][:2] if s.last>=0 else (0,0)
    a=array('h',[len(s.tiles),s.kinds,len(s.past),len(s.bar),stock,int(s.mixed),s.held,s.last_kind,*last])
    a.extend(s.bar)
    for values in [s.cleared,s.out]:
        a.extend((list(values)+[0]*s.kinds)[:s.kinds])
    for t in s.tiles:
        a.extend((t.x,t.y,t.z,t.kind,t.pile,int(t.lit)))
    return a


if __name__=='__main__':
    prepare()
