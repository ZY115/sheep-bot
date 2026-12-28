"""Evaluate recorded first taps at independently proved failure boundaries.

Input queries, per-card labels and witnesses remain in the local directory.
Only ranks and counts are exported. A cold reply to the frozen observation
does not reproduce the original client's internal continuation state.
"""
import argparse
import json
from record import BASE,rows,write,sha
from pixel_audit import parse
from device import Session,parameters,solver


def analyze(batch,alternatives,exe):
    folder=BASE/batch
    checks={int(v['case']):v for v in rows(folder/'checked.csv')}
    for r in sorted(rows(folder/'diagnostic/cases.csv'),key=lambda a:int(a['case'])):
        if r['status']!='lost' or int(r['hi'])!=1+int(r['lo']):continue
        i=int(r['case'])
        step=int(r['hi'])
        entry=checks[i]
        source=entry['policy']
        record=json.loads((BASE/(entry['name']+'.local')).read_text(encoding='utf8'))
        chosen=rows(folder/f'{i}.taps.csv')[step-1]
        after=int(chosen['after'])
        if after+1!=step:continue
        q,a=next(p for p in record['frames'] if parse(p[0])[0]==after)
        n,obs=parse(q)
        labels={ (int(k['x']),int(k['y'])):int(k['status'])
                 for k in rows(folder/f'diagnostic/{i}.labels.csv')
                 if int(k['after'])==n and k['legal']=='1' }
        order=[int(l.split()[0])for l in a.splitlines()if l and l[0].isdigit()]
        assert len(set(order))==len(order) and int(chosen['tile'])==order[0]
        assert all(obs[u][-1] and obs[u][:2] in labels for u in order)
        values=[labels[obs[u][:2]] for u in order]
        assert values[0]==0
        win=[j+1 for j,val in enumerate(values)if val==1]
        assert sum(val==1 for val in labels.values())>=len(win)
        row=dict(original=source,case=i,step=step,occupied=int(q.splitlines()[1].split()[1]),
                 legal=len(labels),known_winners=list(labels.values()).count(1),
                 unknown=list(labels.values()).count(-1),candidates=len(order),
                 best_live=min(win)if win else '',worst_live=max(win)if win else '')
        for name in [source]+alternatives.get(source,[]):
            with Session(exe,solver.NET,parameters(name))as proc:
                reply=proc.request(q,30)
                pick=int(next(l for l in reply.splitlines()if l.startswith('line ')).split()[1])
            assert obs[pick][-1] and obs[pick][:2] in labels
            yield dict(**row,reply=name,rank=order.index(pick)+1 if pick in order else '',
                       live=labels[obs[pick][:2]])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('batch')
    p.add_argument('build')
    p.add_argument('out')
    p.add_argument('variants',nargs='*',help='original=policy1,policy2')
    a=p.parse_args()
    variants={s.split('=')[0]:s.split('=')[1].split(',') for s in a.variants}
    exe=BASE/a.build/'observe.exe'
    target=BASE/a.out
    out=list(analyze(a.batch,variants,exe))
    if not out:raise ValueError('no resolved decision boundary')
    target.mkdir(exist_ok=False)
    write(target/'ranks.csv',out)
    meta=dict(exe=sha(exe),code=sha(__file__),ranks=sha(target/'ranks.csv'),
              traces=sha(BASE/a.batch/'checked.csv'),boundaries=sha(BASE/a.batch/'diagnostic/cases.csv'),
              policies={s:parameters(s)for s in sorted({r['reply'] for r in out})})
    (target/'ranks.json').write_text(json.dumps(meta,indent=2,sort_keys=True)+'\n')
    for r in out:
        print(r['step'],r['original'],r['reply'],r['rank'],r['live'])
