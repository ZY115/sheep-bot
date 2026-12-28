"""Additional exact search on synthetic pilot cases with undetermined no-item status only."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import sys
from pilots import PILOT,EXE,linked
from evidence import WORK,HERE,digest,save
from certificates import solve


def load(row):
    file = PILOT/(row['case']+'.txt')
    assert digest(file)==row['sha256']
    a = {(x,y,-z):k for x,y,z,k in [map(int,line.split()) for line in file.read_text().splitlines()]}
    assert len(a)==int(row['n']) and all(t%3==0 for t in Counter(a.values()).values())
    return a


def task(spec):
    row,bits,limit,variants = spec
    layout = load(row)
    attempts = []
    for direction,variant in variants:
        q = solve(layout,direction,6,limit,bits,variant)
        attempts.append(q)
        if q['status']!='unknown':break
    print(row['case'],q['status'],[t['deepest'] for t in attempts],flush=True)
    return int(row['case']),q['status'],attempts


def main(a):
    assert sys.platform=='win32' and __debug__
    assert a.base.isalnum() and a.name.isalnum() and a.name!=a.base
    assert 1<=a.jobs<=16 and 10<=a.bits<=26 and (1<<a.bits)*a.jobs*41<12*2**30
    path = WORK/(a.base+'_cases.csv')
    info = json.loads((WORK/(a.base+'.json')).read_bytes())
    meta = list(csv.DictReader((PILOT/'manifest.csv').read_text().splitlines()))
    rows = [(r['case'],r['group'],r['status']) for r in csv.DictReader(path.read_text().splitlines())]
    assert len(meta)==len(rows)==1600
    assert info['build']['exe']==digest(EXE) and info['build']['sha256']==digest(HERE/'slotproof.cpp')
    assert linked(rows)['groups']==info['groups']
    variants = [tuple(map(int,v.split(','))) for v in a.choices]
    jobs=[]
    for j,(case,group,status) in enumerate(rows):
        assert str(j)==case==meta[j]['case'] and group==meta[j]['group']
        if status=='unknown':
            jobs.append((meta[j],a.bits,a.limit,variants))
    assert jobs
    trace={}
    with ThreadPoolExecutor(a.jobs) as pool:
        for j,status,records in pool.map(task,jobs):
            assert rows[j][2]=='unknown'
            rows[j] = (*rows[j][:2],status)
            trace[j]=records
    fresh=linked(rows)
    assert fresh['sources']==info['sources']
    output=WORK/(a.name+'_cases.csv')
    with output.open('x',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['case','group','status'])
        w.writerows(rows)
    fresh.update(build=info['build'],base=digest(path),cases=digest(output),options=vars(a),
                 trace=trace,source=digest(HERE/'refine.py'))
    print(fresh['groups']['all'])
    save(a.name,fresh)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('base')
    p.add_argument('name')
    p.add_argument('--jobs',type=int,default=16)
    p.add_argument('--bits',type=int,default=24)
    p.add_argument('--limit',type=int,default=30000000)
    p.add_argument('--choices',nargs='+',default=['1,0','0,15','1,18','0,11'])
    main(p.parse_args())
