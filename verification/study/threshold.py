"""Fresh practice controls for the simultaneous feasibility test, separate
from the ten-family blind judge. Recompute comparisons from the row file."""
from pathlib import Path
import argparse
import csv
import io
import gzip
import json
import hashlib
from collections import Counter
from run import BASE,pair,sha,rows
from record import ROOT,write,pack

NAMES='reference complete six before_three from_three same same_six two two_or_six middle'.split()
TRIALS=16384
HERE=Path(__file__).resolve().parent


def scores(lines,n,interval):
    policies={key:{} for key in NAMES}
    checks=0
    for index,r in enumerate(lines):
        i,j=divmod(index,len(NAMES))
        assert int(r['case'])==i and r['arm']==NAMES[j] and 0<=i<n
        exact=int(r['verified'])
        assert exact==int(i%interval==0)
        checks+=exact
        reference=policies['reference'].get(i,r)
        assert all(reference[k]==r[k] for k in ('identity','n'))
        a,b=int(r['steps']),int(r['n'])
        assert a%3==0 and a<=b and (a==b)==bool(int(r['win']))
        t=int(r['first'])
        slot=int(r['slot'])
        assert (r['path']==reference['path'])==(t<0)
        if t<0:assert a==int(reference['steps']) and slot==-1
        else:
            assert t<min(a,int(reference['steps'])) and 0<=slot<=6 and slot%3==t%3
            assert r['from']!=r['to'] and 0<=int(r['same'])<=1
            equal=int(r['same'])
            assert [False,True,slot==6,slot<3,slot>=3,equal,slot==6 and equal,slot==2,slot in (2,6),3<=slot<6][j]
        policies[r['arm']][i]=r
    initial=policies['reference']
    assert len(initial)==n and len({r['identity'] for r in initial.values()})==n
    report=[]
    for name,p in policies.items():
        assert len(p)==n
        aim=pair(initial,p)
        lo,hi=aim.pop('ci95_pp')
        changed=Counter(int(r['slot']) for r in p.values())
        assert sum(changed[k] for k in range(7))==aim['paths_changed']
        report.append(dict(arm=name,cases=n,wins=sum(int(r['win']) for r in p.values()),
                           ref=sum(int(r['win']) for r in initial.values()),**aim,low=lo,high=hi,
                           same_symbol=sum(int(r['same'])>0 for r in p.values()),
                           **{'slot_'+str(k):changed[k] for k in range(7)}))
    return report,checks


def verify(folder):
    info=json.loads((folder/'settings.json').read_text())
    raw=gzip.decompress((folder/'plays.csv.gz').read_bytes())
    assert hashlib.sha256(raw).hexdigest()==info['digest']
    result,count=scores(csv.DictReader(io.StringIO(raw.decode())),info['games'],info['interval'])
    assert info['individual']==count
    assert rows(folder/'decisions.csv')==[{k:str(v) for k,v in r.items()} for r in result]
    print(folder.name,info['games'],'cases,',count,'separate replays checked',flush=True)


def save():
    src=BASE/'threshold'/'plays.csv'
    with src.open() as f:
        report,checks=scores(csv.DictReader(f),TRIALS,256)
    dest=ROOT/'39-eligibility'
    dest.mkdir(exist_ok=False)
    settings=dict(seed=2077419603,games=TRIALS,jobs=5,interval=256,
                  toolchain='zig 0.15.2 x86_64_v3 C++20 O3 -ffast-math -fno-sanitize=all -s',
                  digest=sha(src),individual=checks,exe=sha(BASE/'partition.exe'),
                  geometry=sha(BASE/'hs1/height-24.bin'),actor=sha(BASE/'vision1/player-16000.bin'),
                  source={k:sha(HERE/k) for k in ('partition.cpp','gpu/after.cpp','gpu/diverse.hpp','gpu/flow.hpp',
                                                'gpu/capacity.h','gpu/space.hpp','gpu/skyline.hpp')})
    (dest/'settings.json').write_text(json.dumps(settings,indent=2)+'\n')
    pack(src,dest/'plays.csv.gz')
    write(dest/'decisions.csv',report)
    verify(dest)
    for r in report:print(r['arm'],r['wins'],r['gained'],r['lost'],r['low'],r['high'],r['p'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--save',action='store_true')
    if p.parse_args().save:save()
    else:verify(ROOT/'39-eligibility')
