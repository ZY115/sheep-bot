"""Generate disjoint matched layouts, independently verify all histograms."""
from collections import Counter,defaultdict
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
from record import write
from run import BASE,rows,sha

STYLES=['ordered','within','across','mirror','local','random']


def height(cards):
    # Recompute the longest chain with only rectangle tests and sorted z.
    done=[]
    h={}
    for x,y,z in sorted(cards,key=lambda p:p[2]):
        q=x,y,z
        assert 0<=x<=56 and 0<=y<=72 and z>0 and q not in h
        underneath=[p for p in done if abs(p[0]-x)<8 and abs(p[1]-y)<8]
        assert all(p[2]<z for p in underneath)
        h[q]=1+max((h[p] for p in underneath),default=0)
        done.append(q)
    return [h[q] for q in cards]


def verify(path,other,exe):
    records=rows(path/'panels.csv')
    assert len(records)%120==0
    groups=defaultdict(list)
    for r in records:groups[r['panel']].append(r)
    source={p:sha(p) for p in ('solver/core.hpp','solver/levels.hpp','verification/study/stress.cpp')}
    known={r['sha256'] for tag in ('dev','pilot','hold','lock') for r in rows(BASE/tag/'manifest.csv')}
    layouts=set()
    old_seeds=set()
    for source_dir in other:
        for r in rows(source_dir/'manifest.csv'):
            known.add(r['sha256']);layouts.add(r['geometry']);old_seeds.add(r['seed'])
    seeds=set()
    for idx,group in groups.items():
        assert [r['group'] for r in group]==STYLES
        seed=group[0]['seed']
        assert seed not in old_seeds and seed not in seeds
        seeds.add(seed)
        for k,r in enumerate(group):
            src=path/(r['case']+'.txt')
            r['sha256']=sha(src)
            assert seed==r['seed'] and int(r['case'])==6*int(idx)+k
            assert r['sha256'] not in known
            known.add(r['sha256'])
            deck=[tuple(map(int,line.split())) for line in src.read_text().splitlines()]
            assert int(r['n'])==len(deck) and len(deck)%3==0
            coords=[a[:3] for a in deck]; labels=[a[3] for a in deck]
            r['geometry']=hashlib.sha256(str(sorted(coords)).encode('ascii')).hexdigest()
            if not k:
                assert r['geometry'] not in layouts
                layouts.add(r['geometry'])
                ref=coords; h=height(ref); prior=labels
                inv=Counter(prior);bins=Counter(zip(h,prior))
                assert set(inv)==set(range(15)) and all(n%3==0 for n in inv.values())
            else:assert coords==ref
            assert max(h)==int(r['peak']) and Counter(labels)==inv
            diff=sum((bins-Counter(zip(h,labels))).values())
            assert sum(a!=b for a,b in zip(prior,labels))==int(r['different'])
            assert diff==int(r['layer_distance'])
            assert (diff==0)==(r['group'] in ('ordered','within','mirror'))
    cells=Counter((r['group'],r['shape'],r['noise']) for r in records)
    assert len(cells)==120 and len(set(cells.values()))==1
    manifest=path/'manifest.csv'
    ids=path/'all.ids'
    order=''.join(r['case']+'\n' for r in records)
    if manifest.exists():
        assert rows(manifest)==records and ids.read_text()==order
    else:
        write(manifest,records)
        ids.write_text(order)
    out=dict(panels=len(groups),cases=len(records),first=records[0]['seed'],source=source,
             manifest=sha(path/'manifest.csv'),exe=sha(exe))
    definition=path/'definition.json'
    if definition.exists():
        previous=json.loads(definition.read_text())
        assert all(previous[k]==out[k] for k in ('manifest','panels','cases','first'))
        if out!=previous:print('Current source or binary differs. Rebuild with --replica and compare manifests.')
    else:definition.write_text(json.dumps(out,indent=2)+'\n')
    print(path,out,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--replica',action='store_true')
    a=p.parse_args()
    done=[]
    todo=[('smoke',20,625169489)] if a.smoke else [('dev',320,3093578581),('test',960,3803419417)]
    for tag,n,seed in todo:
        original=BASE/('pressure-'+tag)
        path=BASE/('replica-'+tag) if a.replica else original
        exe=BASE/('stress-check.exe' if a.replica else 'stress.exe')
        if not a.check:subprocess.run([exe,path,str(n),str(seed)],check=True)
        verify(path,done,exe);done.append(path)
        if a.replica:assert (original/'manifest.csv').read_bytes()==(path/'manifest.csv').read_bytes()
