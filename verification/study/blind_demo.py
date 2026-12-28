"""Replay the anonymous reconstruction from an empty tray, using archived weights.

Only standard-library Python and the local observe executable are needed.
No GUI, device, account, network or default configuration is used.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from prefix import Replay, Pipe, load_start, solver
from diagnose import check_path

HERE=Path(__file__).resolve().parent
RESULTS=HERE/'results'
DATA=RESULTS/'93-solution'
POLICY='savepay50v1'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def weights():
    meta=json.loads((DATA/'rep69a.json').read_text())
    params=meta['params'][POLICY]
    cfg=params['cfg'].copy()
    catalog=json.loads((DATA/'coefficients.json').read_text())
    for name,h in params['checksums'].items():
        ref=catalog[cfg[name]]
        path=(RESULTS/ref['file']).resolve()
        if (not path.is_relative_to(RESULTS) or path.suffix!='.bin'
            or digest(path)!=h or ref['sha256']!=h):
            raise ValueError(f'Weight check failed for {name}')
        cfg[name]=str(path)
    if not all(k.startswith('STUDY_') for k in cfg):
        raise ValueError('Unexpected policy option')
    return cfg


class Direct(Pipe):
    def __init__(self,exe,cfg):
        self.search=0
        env={k:v for k,v in os.environ.items() if not k.startswith('STUDY_')}
        env.update(cfg)
        self.child=subprocess.Popen([str(exe.resolve()),str(solver.NET),'--session'],
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE,env=env)

    def request(self,text,timeout):
        answer=super().request(text,timeout)
        self.search+=int(any(a and a[0].isdecimal() and int(a.split()[3])>0
                          for a in answer.splitlines()))
        return answer


def change_hidden(game,v,rng):
    # Include only positions with no recognized tile at any height.
    # Leave the currently observable state unchanged even for stacks.
    known={(t.x,t.y) for t in v.tiles}
    extra=[r for r in game.left if (r[1],r[2]) not in known]
    before=[r[3] for r in extra]
    after=before[:]
    rng.shuffle(after)
    changed=sum(x!=y for x,y in zip(before,after))
    try:
        for card,t in zip(extra,after):card[3]=t
        observed=game.observe()
        if observed!=v:
            raise ValueError('Hidden substitutions affected the public observation')
        return observed,changed
    finally:
        for card,t in zip(extra,before):card[3]=t


def replay(exe,cfg,threshold=.4,rename=0,transform=0,perturb=False):
    rng=random.Random(149702107+rename*1009+transform)
    kinds=load_start('corrected').kinds
    game=Replay(solver.Situation([],[],kinds,[0]*kinds,[0]*kinds,hidden=-1),threshold)
    rename_table=list(range(kinds))
    if rename:rng.shuffle(rename_table)
    xmax=max(r[1] for r in game.left)
    ymax=max(r[2] for r in game.left)
    for r in game.left:
        r[3]=rename_table[r[3]]
        if transform&1:r[1]=xmax-r[1]
        if transform&2:r[2]=ymax-r[2]
        if transform&4:r[1],r[2]=r[2],r[1]
    rng.shuffle(game.left)
    index={r[0]:i for i,r in enumerate(game.left)}
    judge=[(x,y,-z,t) for _,x,y,t,z in game.left]
    trace=[]
    load=Counter()
    pile_taps=changed_frames=changed_faces=0
    with Direct(exe,cfg) as pipe:
        while game.left:
            v=game.observe()
            assert v.hidden==-1 and len(v.past)==len(trace)
            if perturb:
                v,n=change_hidden(game,v,rng)
                changed_faces+=n
                changed_frames+=n>0
            move=solver.decide(v,rollouts=240,threads=1,seconds=0,most=12,
                               seed=1+len(trace),session=pipe)
            if not move.line:break
            assert len(move.line)==1 and 0<=move.line[0]<len(v.tiles)
            target=v.tiles[move.line[0]]
            assert target.lit
            pile_taps+=target.pile>0
            game.mind=list(move.mind)
            trace.append(game.take(target))
            load[len(game.bar)]+=1
    won=not game.left and not game.bar
    check_path(judge,[index[t] for t in trace],won)
    return dict(threshold=threshold,rename=rename,transform=transform,steps=len(trace),
                win=int(won),searches=pipe.search,max_occupied=max(load,default=0),
                six_slots=load[6],piles=pile_taps,changed_frames=changed_frames,
                changed_faces=changed_faces,path=hashlib.sha256(json.dumps(trace).encode()).hexdigest())


def main(a):
    if not __debug__:raise RuntimeError('Use Python without -O')
    config=weights()
    if a.orient:config['STUDY_ORIENTATION']=str(a.orient)
    if a.hide_partial:config['STUDY_LENS']='2'
    cases=[(0,0,False)]
    if a.challenge:
        cases.extend([(0,0,True),*((i,0,False) for i in range(1,13)),
                      *((0,k,False) for k in range(1,8))])
    result=[]
    for rename,transform,perturb in cases:
        item=replay(a.exe,config,a.threshold,rename,transform,perturb)
        result.append(item)
        print(f"rename {rename} transform {transform} steps {item['steps']} "
              f"win {item['win']} search {item['searches']} "
              f"same path {item['path']==result[0]['path']}",flush=True)
    # Compare a recorded digest only after the child has exited.
    matched=next((r for r in csv.DictReader((DATA/'rep69b.csv').open())
                  if int(r['offset'])==0 and float(r['threshold'])==a.threshold),None)
    if matched:print('Matches archived path',matched['path']==result[0]['path'])
    print('Decision executable',digest(a.exe))
    if a.csv:
        with a.csv.open('x',newline='',encoding='utf8') as f:
            writer=csv.DictWriter(f,list(result[0]))
            writer.writeheader()
            writer.writerows(result)
    if a.strict:
        if not a.orient and not a.hide_partial:
            assert matched and result[0]['path']==matched['path']
        assert all(not r['searches'] and r['path']==result[0]['path']
                   for r in result if a.orient or not r['transform'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('exe',type=Path)
    p.add_argument('--threshold',default=.4,type=float)
    p.add_argument('--orient',choices=(0,1,2,3),type=int,default=0)
    p.add_argument('--hide-partial',action='store_true')
    p.add_argument('--challenge',action='store_true')
    p.add_argument('--strict',action='store_true')
    p.add_argument('--csv',type=Path)
    main(p.parse_args())
