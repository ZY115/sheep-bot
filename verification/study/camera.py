"""Isolate input errors in synthetic phone histories. Never read a device."""
from pathlib import Path
import argparse
import io
import json
import csv
from collections import Counter
import os
import subprocess
from decider import parameters
from run import BASE,indexed,sha

def align(case,req):
    # The camera uses its own origin. Register against *bright* cells in
    # the initial scene for this offline attribution only.
    deck=[tuple(map(int,line.split())) for line in (BASE/'dev'/f'{case}.txt').read_text().splitlines()]
    visible=[(x,y) for x,y,z,t in deck if not any(abs(dx-x)<8 and abs(dy-y)<8 and dz>z
                                                  for dx,dy,dz,_ in deck)]
    lines=req.splitlines()
    tiles=[list(map(int,l.split())) for l in lines[5:5+int(lines[4].split()[1])]]
    shifts=Counter((u-x,v-y) for x,y,z,t,p,b in tiles if b for u,v in visible)
    (dx,dy),best=shifts.most_common(1)[0]
    if best<.8*len(visible):raise ValueError('unregistered first observation')
    return dx,dy

def record(case,idx,req,shift):
    lines=req.splitlines()
    types,moves,shuffles,undos=map(int,lines[0].split()[:4])
    assert not any([moves,shuffles,undos])
    a=lines[1].split()
    assert a[0]=='bar' and len(a)==2+int(a[1])
    n=int(lines[4].split()[1])
    h=int(lines[5+n].split()[1])
    f=int(lines[7+n+h].split()[1])
    assert lines[4].startswith('tiles ') and lines[7+n+h].startswith('fog ')
    result=[f'{case} {idx} {types} {a[1]} {n} {h} {f} {shift[0]} {shift[1]}',' '.join(a[2:])]
    result+=lines[5:5+n]+lines[6+n:6+n+h]+lines[8+n+h:8+n+h+f]
    return '\n'.join(result)

def compare(exe,globs,policy):
    manifest=indexed(BASE/'dev'/'manifest.csv')
    frames=[]
    for pat in globs:
        for path in sorted(BASE.glob(pat+'*.frames')):
            case=int(path.stem.split('-')[-1])
            assert sha(BASE/'dev'/f'{case}.txt')==manifest[case]['sha256']
            for j,line in enumerate(path.read_text(encoding='utf8').splitlines()):
                req,resp=json.loads(line)
                if not j:shift=align(case,req)
                frames.append(record(case,j,req,shift))
    assert frames
    env={k:v for k,v in os.environ.items() if not k.startswith('STUDY_')}
    env.update(parameters(policy))
    proc=subprocess.run([exe,BASE/'dev'],input='\n'.join(frames)+'\n',env=env,
                        stdout=subprocess.PIPE,text=True,check=True)
    rows=[{k:int(v) for k,v in row.items()} for row in csv.DictReader(io.StringIO(proc.stdout))]
    assert len(rows)==len(frames)
    return rows

def totals(data):
    return {k:sum(row[k] for row in data) for k in list(data[0])[3:]}

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('exe',type=Path)
    p.add_argument('policy')
    p.add_argument('globs',nargs='+')
    p.add_argument('--table',type=Path)
    a=p.parse_args()
    d=compare(a.exe,a.globs,a.policy)
    valid=[r for r in d if not r['invalid_history'] and r['ideal_active'] and r['camera_active']]
    print(len(d),'records',len(set(r['case'] for r in d)),'boards')
    print(totals(d))
    if valid:print(len(valid),'paired',totals(valid))
    if a.table:
        with a.table.open('x',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(d[0]))
            w.writeheader()
            w.writerows(d)
