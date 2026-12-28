"""Generate an earlier attempt per synthetic shape and discard its colors on the observation side."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from experiments import data, cards, WORK, JOBS, LOCKS, paired, match, FAMILIES, digest, fingerprints
import argparse
import subprocess


def observe_geometry(s):
    # The running game exports only live observations to this recorder.
    old = [(x,y,3000-z) for x,y,z,_ in s.past]
    bright = [(t.x,t.y) for t in s.tiles if t.lit and t.x<1000 and t.y<80]
    loc = set(old)
    for x,y in bright:
        loc.add((x,y,1+max((d for u,v,d in old if abs(x-u)<8 and abs(y-v)<8),default=0)))
    return loc


class Recording(paired.Board):
    def observe(self):
        s,ids = super().observe()
        history.update(observe_geometry(s))
        return s,ids


def attempt(row,name):
    # The judge uses independent anonymous labels and never reuses a target assignment.
    geom = [v[:3] for v in cards(row,name)]
    rng = Random(int(row['seed'])+41010000)
    kinds = rng.sample(range(15),15)
    symbols = [kinds[(i//3)%15] for i in range(len(geom))]
    rng.shuffle(symbols)
    return Recording([(*p,t) for p,t in zip(geom,symbols)],rng.randrange(1<<52))


def start(cfg):
    match.initialize(cfg)
    match.board = attempt


def run(row):
    global history
    history = set()
    r = match.episode(row)
    shape = sorted(history)
    assert all(0<=x<80 and 0<=y<80 and 0<d<100 for x,y,d in shape)
    return shape,r['win']


def main(name):
    assert __debug__ and sys.platform=='win32'
    cfg = match.parse(['donor','carry'])
    cfg.dataset = name
    root = WORK/name
    items = data(name)[::len(FAMILIES)]
    assert all(r['group']=='urn' for r in items)
    out = root/'previous'
    out.mkdir()
    signature = fingerprints(cfg)
    info = {'geometry_only':True,'dataset':LOCKS[name],'script':digest(Path(__file__)),
            'head':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            'jobs':JOBS,'threads':1,'rollouts':paired.SIMS,'backend':paired.MODEL,'files':signature}
    sizes = []
    seen = total = 0
    solutions = 0
    hashes = []
    with ProcessPoolExecutor(JOBS,initializer=start,initargs=(cfg,)) as pool:
        for i,(row,(points,won)) in enumerate(zip(items,pool.map(run,items))):
            assert i==int(row['shape'])
            # Integrity check only, performed after this separate historical game has ended.
            deck = sorted(cards(row,name),key=lambda v:-v[2])
            true = set()
            for x,y,z,_ in deck:
                d = 1+max((k for u,v,k in true if abs(x-u)<8 and abs(y-v)<8),default=0)
                true.add((x,y,d))
            assert set(points)<=true and len(true)==len(deck)
            assert {p for p in true if p[2]==1}=={p for p in points if p[2]==1}
            observed = set(points)
            assert all((u,v,t) in observed for x,y,d in points for u,v,t in true
                       if t<d and abs(x-u)<8 and abs(y-v)<8)
            raw = (' '.join(map(str,[len(points),*(x for p in points for x in p)]))+'\n').encode()
            (out/f'{i}.txt').write_bytes(raw)
            hashes.append(sha256(raw).hexdigest())
            sizes.append(len(points)/len(true))
            total+=len(true)
            seen+=len(points)
            solutions+=won
            if (i+1)%160==0:print(i+1,seen,total,flush=True)
    assert len(items)==len(sizes) and fingerprints(cfg)==signature
    info.update(positions=seen,total=total,full=sum(z==1 for z in sizes),games=len(items),
                wins=solutions,minimum=min(sizes),mean=sum(sizes)/len(sizes),hashes=hashes)
    (out/'info.json').write_text(json.dumps(info,indent=2,sort_keys=True)+'\n',newline='\n')
    print(name,len(items),solutions,info['full'],info['mean'],digest(out/'info.json'))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('dataset',choices=['sample','validate','confirm'])
    main(p.parse_args().dataset)
