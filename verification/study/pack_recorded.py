"""Package anonymous decision summaries without exporting the private rollouts."""
from collections import Counter
import argparse
import json
from pathlib import Path
import re
import shutil
from record import BASE, ROOT, sha, indexed, rows, check_params, write


def summarize(name,groups):
    dst=ROOT/name
    dst.mkdir(exist_ok=False)
    numbers=[]
    intervals=[]
    weights={sha(q):q for q in ROOT.glob('*/weights/**/*.bin')}
    refs={}
    for item in groups:
        sample,build,folder=item.split('/')
        folder,_,kind=folder.partition(':')
        assert kind in ('','wins')
        src=BASE/(sample+'.csv')
        meta=json.loads(src.with_suffix('.json').read_text())
        assert sha(src)==meta['csv'] and meta['permuted']
        assert sha(BASE/build/'observe.exe')==meta['exe']
        shutil.copyfile(BASE/build/'observe.json',dst/(build+'.json'))
        for g in meta['params'].values():
            check_params(g['cfg'])
            for k,h in g['checksums'].items():
                p=Path(g['cfg'][k])
                assert sha(p)==h and p.suffix=='.bin'
                if h not in weights:
                    weights[h]=dst/'weights'/p.relative_to(BASE)
                    weights[h].parent.mkdir(exist_ok=True,parents=True)
                    shutil.copyfile(p,weights[h])
                    assert sha(weights[h])==h
                refs[p.as_posix()]=dict(sha256=h,file=weights[h].relative_to(ROOT).as_posix())
        traces={}
        for r in rows(src):
            assert r['arm'] in meta['params'] and re.fullmatch(r'[a-f0-9]{64}',r['path'])
            assert all(str(v).replace('.','').lstrip('-').isdigit()
                       for k,v in r.items() if k not in ('path','arm'))
            assert int(r['win'])==int(int(r['steps'])==234)
            traces[(r['arm'],r['offset'],r['path'])]=r
        for p in [src,src.with_suffix('.json')]:shutil.copyfile(p,dst/p.name)
        if folder=='none':continue
        d=BASE/folder
        checked=indexed(d/'checked.csv')
        audit={(r['arm'],r['offset'],r['path']) for r in checked.values()}
        assert len(audit)==len(checked)
        assert audit=={k for k,r in traces.items() if kind!='wins' or int(r['win'])}
        for r in checked.values():
            v=traces[r['arm'],r['offset'],r['path']]
            assert r['steps']==v['steps'] and r['win']==v['win']
        shutil.copyfile(d/'checked.csv',dst/(sample+'-checked.csv'))
        cases=indexed(d/'diagnostic/cases.csv') if (d/'diagnostic').is_dir() else {}
        assert set(cases)=={j for j,v in checked.items() if not int(v['win'])}
        for j,r in sorted(cases.items()):
            v=checked[j]
            lo,hi=int(r['lo']),int(r['hi'])
            assert -1<=lo<hi<=int(v['steps'])
            if hi!=lo+1 or lo<int(v['offset']):
                assert r['status']=='unknown'
                intervals.append(dict(sample=sample,case=j,arm=v['arm'],offset=v['offset'],
                                      steps=v['steps'],lo=lo,hi=hi,status=r['status']))
                continue
            assert r['status']=='lost' and int(r['boundary'])==hi
            deck=[int(a.split()[3]) for a in (d/f'{j}.txt').read_text().splitlines()]
            taps=[int(t['judge']) for t in rows(d/f'{j}.taps.csv')]
            assert len(taps)==int(v['steps']) and len(set(taps))==len(taps)
            tray=sum(n%3 for n in Counter(deck[x] for x in taps[:lo]).values())
            numbers.append(dict(sample=sample,case=j,arm=v['arm'],offset=v['offset'],
                            steps=len(taps),tray=tray,last_live=lo,first_dead=hi,delay=len(taps)-hi))
    if numbers:write(dst/'boundaries.csv',numbers)
    if intervals:write(dst/'intervals.csv',intervals)
    print('resolved',len(numbers),Counter((s['sample'],s['offset'],s['first_dead']) for s in numbers))
    (dst/'coefficients.json').write_text(json.dumps(refs,sort_keys=True,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('groups',nargs='+',help='replay/build/audit or replay/build/audit:wins')
    a=p.parse_args()
    summarize(a.name,a.groups)
