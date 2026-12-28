"""Bound no-prop solvability on the old synthetic pilot independently of player scores."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import subprocess
import sys
import csv
import json
from certificates import encode, verify, EXE
from evidence import digest, WORK, ROOT, HERE, save

SELECT = ROOT/'out/foresight'
PILOT = SELECT/'pilot'
STRATEGIES = ('barePilot','carry','soloG')
RANGES = [(1,0),(0,3),(1,7),(0,1),(1,13),(0,6)]


def many(entries,cap,budget,bits):
    n = len(entries)
    answers = [None]*n
    for d,v in RANGES:
        remaining = [j for j in range(n) if answers[j] is None]
        if not remaining:break
        batch = ''.join(encode(entries[j],d,cap,budget,bits,v) for j in remaining)
        output = subprocess.check_output([EXE],input=batch,text=True).splitlines()
        assert len(output)==len(remaining)
        for i,line in zip(remaining,output):
            state,*row = line.split()
            steps,hits,depth,peak,*route = map(int,row)
            if state=='unknown':
                assert not route and steps==budget
                continue
            if state=='found':assert verify(entries[i],route)==peak<=cap
            else:assert state=='impossible' and not peak and not route
            answers[i] = state
    return [x or 'unknown' for x in answers]


def process(task):
    data,budget,bits = task
    maps = []
    for r in data:
        buf = (PILOT/(r['case']+'.txt')).read_bytes()
        assert sha256(buf).hexdigest()==r['sha256']
        a = {(x,y,-z):k for x,y,z,k in [map(int,line.split()) for line in buf.splitlines()]}
        assert len(a)==int(r['n']) and all(t%3==0 for t in Counter(a.values()).values())
        maps.append(a)
    labels = many(maps,6,budget,bits)
    return [(d['case'],d['group'],label) for d,label in zip(data,labels)]


def linked(rows):
    groups = {}
    heads = {}
    for name in STRATEGIES:
        src = SELECT/'trials'/name
        data = list(csv.DictReader((src/'games.csv').read_text().splitlines()))
        cfg = json.loads((src/'meta.json').read_bytes())
        assert cfg['manifest']==digest(PILOT/'manifest.csv')
        assert len(data)==len(rows) and cfg['threads']==1 and cfg['jobs']==16 and cfg['rollouts']==240
        heads[name] = dict(manifest=cfg['manifest'],records=digest(src/'games.csv'),head=cfg['head'])
        groups[name] = data
    stats = {}
    for i,(cid,g,status) in enumerate(rows):
        for name,r in groups.items():
            assert (r[i]['case'],r[i]['group'])==(cid,g)
        if status=='impossible':assert not int(groups['barePilot'][i]['win'])
        if status=='unknown' and int(groups['barePilot'][i]['win']):status='won_by_bare'
        for key in [g,'all']:
            c = stats.setdefault(key,Counter())
            c['n']+=1
            c[status]+=1
            for name,r in groups.items():
                c[name+'_wins']+=int(r[i]['win'])
                c[name+'_missed_proven']+=int(status in ('found','won_by_bare') and not int(r[i]['win']))
    return dict(sources=heads,groups=stats)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--budget',type=int,default=100000)
    parser.add_argument('--bits',type=int,default=18)
    parser.add_argument('--name',default='pilotproof')
    args = parser.parse_args()
    assert sys.platform=='win32' and __debug__
    build = json.loads(EXE.with_suffix('.json').read_bytes())
    assert digest(EXE)==build['exe'] and digest(HERE/build['source'])==build['sha256']
    data = list(csv.DictReader((PILOT/'manifest.csv').read_text().splitlines()))
    assert len(data)==1600
    rows = []
    tasks = [(data[i:i+10],args.budget,args.bits) for i in range(0,len(data),10)]
    with ProcessPoolExecutor(16) as pool:
        for block in pool.map(process,tasks):
            rows.extend(block)
            if len(rows)%160==0:print(len(rows),Counter(r[2] for r in rows),flush=True)
    info = linked(rows)
    with (WORK/(args.name+'_cases.csv')).open('w',newline='') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow(['case','group','status'])
        w.writerows(rows)
    info.update(build=build,args=vars(args),variants=RANGES,jobs=16)
    print(info['groups']['all'])
    save(args.name,info)


if __name__=='__main__':
    main()
