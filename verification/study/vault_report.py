"""Intersect post-hoc prefix intervals and recheck each new winning suffix."""
import argparse
from collections import Counter
from run import BASE,sha,rows,indexed
from record import write
from diagnose import check_path


def summarize(stages,dest):
    initial=indexed(BASE/'final-direct/boundary.csv')
    original=indexed(BASE/'pilot24/vs16000n3/games.csv')
    manifest=indexed(BASE/'pilot/manifest.csv')
    data={i:dict(case=i,group=manifest[i]['group'],steps=int(r['steps']),lo=int(r['lo']),
                 hi=int(r['hi']),source=r['source'] if int(r['lo'])>=0 else 'none',cut=r['source'])
          for i,r in initial.items() if r['status']=='unknown'}
    assert len(data)==129
    def status(stage):
        boundaries=sum(r['lo']+1==r['hi']>0 for r in data.values())
        dead=sum(r['hi']==0 for r in data.values())
        unresolved=sum(r['lo']<0 for r in data.values() if r['hi']>0)
        slack=sum(r['hi']-r['lo']-1 for r in data.values())
        print(stage,'boundaries',boundaries,'dead',dead,'open',len(data)-boundaries-dead,
              'start unknown',unresolved,
              'prefixes pending',slack,flush=True)
    status('start')
    history=[]
    for tag in stages:
        prefix=BASE/tag
        wide=tag=='direct-wide'
        added=indexed(prefix/('cases.csv' if wide else 'bounds.csv'))
        for i,a in added.items():
            r=data[i]
            lo=int(a['lo']);hi=int(a['hi'])
            assert -1<=lo<hi<=r['steps']
            if not wide:assert r['lo']<=lo<hi<=r['hi']
            updated=lo>r['lo']
            if updated or (wide and lo>=0):
                file=BASE/'pilot'/f'{i}.txt'
                assert sha(file)==manifest[i]['sha256']
                deck=[tuple(map(int,l.split())) for l in file.read_text().splitlines()]
                taps=[int(t['judge']) for t in rows(BASE/'direct-trace'/f'{i}.taps.csv')]
                code=0
                for t in taps:code=(code*0x9e3779b97f4a7c15+t+1)&((1<<64)-1)
                assert str(code)==original[i]['path'] and len(taps)==r['steps']
                check_path(deck,taps,False)
                witness=list(map(int,(prefix/f'{i}.witness').read_text().split()))
                assert witness[:lo]==taps[:lo]
                check_path(deck,witness,True)
            history.append(dict(case=i,stage=tag,old_lo=r['lo'],old_hi=r['hi'],lo=lo,hi=hi,
                                positive=int(updated),negative=int(hi<r['hi'])))
            if updated:r.update(lo=lo,source=tag)
            if hi<r['hi']:r.update(hi=hi,cut=tag)
            assert r['lo']<r['hi']
        status(tag)
    dest.mkdir(exist_ok=False)
    write(dest/'proofs.csv',[data[i] for i in sorted(data)])
    if history:write(dest/'merges.csv',history)
    for name,available in [('query',lambda r:True),('initial',lambda r:r['lo']<0),('local',lambda r:r['lo']>=0)]:
        keep=[r for r in data.values() if available(r) and r['hi']>r['lo']+1]
        (dest/(name+'.txt')).write_text(''.join(f"{r['case']} {r['lo']} {r['hi']}\n" for r in keep))
    print('remaining',Counter(r['group'] for r in data.values() if r['hi']>r['lo']+1))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dest')
    p.add_argument('stages',nargs='+')
    a=p.parse_args()
    summarize(a.stages,BASE/a.dest)
