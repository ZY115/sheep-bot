"""Use matched observed histories for local postmortem comparisons.

Only anonymous outcomes are written. The unmodified decision process sees
no labels, hidden game graph, witness, deck identifiers or later actions.
After it exits the second process scores its choice. The stock entry uses
one decision from the supplied history, not a fresh playthrough.
"""
from pixel_audit import parse
from device import Session,solver
from decider import parameters
from collections import Counter
from run import rows
import argparse
from pathlib import Path
import json
from run import BASE,sha
from diagnose import check_path

main='planf1e14p500r0'
reference='bothFd48'
check=['stock',main,reference,'relay2e500p','relay3e3000p']
def line(a):
 return list(map(int,next(s.split()[1:]for s in a.splitlines()if s.startswith('line '))))
def run(exe,extra=()):
 for tag,origin in [('d','relay2e500p'),('e','relay3e3000p')]:
    root=BASE/f'pxchecksam82{tag}'
    for case,row in enumerate(rows(root/'checked.csv')):
        prefix=BASE/row['name']
        data=json.loads(prefix.with_suffix('.local').read_text(encoding='utf8'))
        info=json.loads(prefix.with_suffix('.json').read_text(encoding='utf8'))
        assert sha(BASE/'route82/observe.exe')==info['exe'] and len(data['frames'])==int(row['requests'])
        taps=rows(root/f'{case}.taps.csv')
        summary=rows(root/'diagnostic/cases.csv')
        where=next(v for v in summary if int(v['case'])==case)
        after=int(where['lo'])
        assert int(where['hi'])==after+1 and int(taps[after]['after'])==after
        proof=list(map(int,(root/f'diagnostic/{case}.witness').read_text().split()))
        deck=[tuple(map(int,s.split()))for s in (root/f'{case}.txt').read_text().splitlines()]
        assert proof[:after]==[int(r['judge'])for r in taps[:after]]
        check_path(deck,proof,True)
        labels={(int(s['x']),int(s['y'])):s for s in rows(root/f'diagnostic/{case}.labels.csv')if int(s['after'])==after}
        assert all(s['legal']=='1'for s in labels.values())
        assert labels[deck[proof[after]][:2]]['status']=='1'
        assert labels[deck[int(taps[after]['judge'])][:2]]['status']=='0'
        seen=Counter(int(s['status'])for s in labels.values())
        outputs={}
        for policy in check+list(extra):
            with Session(exe,solver.NET,parameters(policy)) as client:
                solver.warm(client)
                for q,old in data['frames']:
                    n,tiles=parse(q)
                    if policy=='stock' and n<after:continue
                    ans=client.request(q,80)
                    if policy==origin:assert line(ans)==line(old)
                    if n==after:break
                assert n==after
                chosen=line(ans)[0]
                assert tiles[chosen][-1]
            label=labels[tiles[chosen][:2]]
            assert int(label['legal'])==1
            outputs[policy]=dict(outcome=int(label['status']),same=int(chosen==line(old)[0]),planned=len(line(ans)))
        struck=int(taps[after]['judge'])
        old=path_info(deck,proof,after,struck)
        yield dict(**old,source=origin,trial=case,decisive=after+1,stop=len(taps),held=int(label['tray']),actions=len(labels),live=seen[1],dead=seen[0],unresolved=len(labels)-seen[1]-seen[0],decisions=outputs)
def path_info(deck,proof,after,wrong):
    # Earlier clicks are physically available in the full graph. Try only
    # moving this one card forward in the independent known solution.
    limit=proof.index(wrong)
    assert limit>after
    kind=deck[wrong][3]
    count=Counter(deck[t][3]for t in proof[:after])
    held=count[kind]%3
    first=limit
    for i in range(after,limit):
        t=proof[i]
        k=deck[t][3]
        count[k]+=1
        if k==kind and first==limit:first=i
        if sum(n%3 for n in count.values())==6 and count[kind]%3<2:
            breach=i
            break
    else:raise AssertionError('The designated action was proved dead')
    # Recheck the actual shifted order with a different tray update.
    rotated=proof[:after]+[wrong]+proof[after:limit]+proof[limit+1:]
    tray=[]
    for idx,t in enumerate(rotated):
        k=deck[t][3]
        if tray.count(k)==2:
            tray.remove(k)
            tray.remove(k)
        else:tray.append(k)
        if len(tray)==7:break
    assert len(tray)==7 and idx==breach+1
    if held==2:
        assert first<limit
        x,y,z,_=deck[proof[first]]
        assert any(abs(u-x)<8 and abs(v-y)<8 and h<z
                   for u,v,h,kind in (deck[i] for i in proof[first+1:limit]))
    return dict(match_in_tray=held,original_turn=limit+1,
                earlier_copy=first+1 if first<limit else None,
                tight_turn=breach+1,rotated_overflow=idx+1)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    p=argparse.ArgumentParser()
    p.add_argument('exe',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--extra',nargs='*',default=[])
    a=p.parse_args()
    records=list(run(a.exe,a.extra))
    with a.output.open('x',encoding='utf8',newline='\n')as f:
        json.dump(dict(exe=sha(a.exe),tracks=records),f,sort_keys=True,indent=2)
        f.write('\n')
    for row in records:
        if row['trial']==0:
            print(row['source'],row['decisive'],row['live'],row['actions'],
                  {k:v['outcome']for k,v in row['decisions'].items()})
