"""Cohort comparison for exact-tap interventions on the one reference puzzle."""
from collections import defaultdict
from pathlib import Path
from reconstructed import parameters, play, Session, solver
from record import BASE, ROOT, rows, sha, write
import json


def main():
    game=ROOT/'133-survival'
    reports=list(rows(game/'rep78b.csv'))
    exe=BASE/'route78'/'observe.exe'
    data=json.loads((game/'rep78b.json').read_text())
    assert data['exe']==sha(exe) and data['csv']==sha(game/'rep78b.csv')
    traces=defaultdict(dict)
    stats={int(r['case']):r for r in rows(game/'boundaries.csv') if r['sample']=='rep78b'}
    seen=set()
    summary=[]
    for j,r in enumerate(reports):
        tag=r['arm']
        cfg=parameters(tag)
        assert cfg==data['params'][tag]['cfg']
        for k,h in data['params'][tag]['checksums'].items():assert sha(Path(cfg[k]))==h
        offset=int(r['offset'])
        assert (tag,offset) not in seen
        seen.add((tag,offset))
        moves=[]
        with Session(exe,solver.NET,cfg) as s:
            out=play(s,offset,float(r['threshold']),int(r['seed']),int(r['most']),permute=710539+j,
                     actions=moves)
        assert all(str(v)==r[k]for k,v in out.items())
        assert out['win']==int(j not in stats)
        traces[tag[:-1],offset][int(tag[-1])]=[m[3]for m in moves]
        first=int(stats[j]['first_dead'])if j in stats else 0
        summary.append(dict(arm=tag,offset=offset,actions=len(moves),first_dead=first,
                            win=out['win'],requests=r['requests']))
    assert len(seen)==32
    for (name,offset),cases in traces.items():
        assert name in ('splitfocus','splitresolve') and set(cases)==set(range(8))
        def divergence(p,q):
            a,b=cases[p],cases[q]
            assert len(a)==len(b) or a[:len(b)]!=b[:len(a)]
            return next((i+offset+1 for i,(x,y)in enumerate(zip(a,b))if x!=y),0)
        def check(i,j,k):
            assert divergence(i,j)==k
            if k:
                assert next(r for r in summary if r['arm']==name+str(i) and r['offset']==offset)['first_dead']==k
        if offset==0:
            check(0,4,156);check(4,6,179);check(6,7,0)
        else:
            check(0,1,157);check(1,3,173);check(3,7,0)
        for r in summary:
            if r['offset']==offset and r['arm'][:-1]==name:
                r['first_different_from_all']=divergence(int(r['arm'][-1]),7)
    target=game/'divergence.csv'
    if target.exists():
        assert list(rows(target))==[{k:str(v)for k,v in r.items()}for r in summary]
    else:write(target,summary)
    print(len(seen),'validated runs and first disagreements')


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions are required')
    main()
