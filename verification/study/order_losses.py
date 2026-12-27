"""Try to order two failures by the last still-solvable tap count.

Work on the overlapping interval only. The two histories have the same
deck but not necessarily the same available tiles or tray. Establishing
a strict inequality is sufficient. Each proof starts with an empty cache.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import json
import subprocess
from compare_phone import CASES, BASE, Audit, rows, sha, write


def relation(lower, upper):
    if min(upper)==0:
        assert max(lower)==-1
        return 'unsolvable'
    if upper[0]<=lower[1]:return 'longer'
    if upper[1]<=lower[0]:return 'shorter'
    if lower[0]==lower[1] and upper[0]==upper[1]==lower[0]+1:return 'equal'
    return 'unknown'


def perform(source, jobs, budget, steps):
    folder=BASE/('both-lost-'+source)
    record=folder/'paired.csv'
    dest=folder/'relative'
    dest.mkdir()
    judge=BASE/'exchange.exe'
    files=CASES[source]
    sides=('stock',files[2])
    sample=rows(record)
    def process(line):
        i=line['case']
        deck=BASE/files[1]/(i+'.txt')
        audit=Audit(deck)
        taps=[folder/t/(i+'.taps.csv') for t in sides]
        seq=[[int(r['judge']) for r in rows(file)] for file in taps]
        lo,hi=([int(line[v+'_'+k])for v in ('stock','new')]for k in ('last_live','first_dead'))
        tests=[]
        tried=set()
        while relation(lo,hi)=='unknown' and len(tests)<steps:
            # An overlap of length one is inconclusive if the two intervals
            # share only a lower endpoint. Test each unclassified endpoint.
            low,high=max(lo),min(hi)
            candidates=[]
            for j in range(2):
                for k in range(max(0,low),high+1):
                    if lo[j]<k<hi[j] and (j,k)not in tried:
                        split=min(k-lo[j],hi[j]-k)
                        candidates.append((int(k in (lo[1-j],hi[1-j])),split,k,j))
            if not candidates:break
            _,_,k,j=max(candidates)
            path=dest/f'{i}-{j}-{k}.witness'
            text=subprocess.check_output([judge,deck,taps[j],str(k),str(budget),str(budget),'1',path],text=True)
            a,b,n,m,x,y,z=map(int,text.split(','))
            assert a==k and b in (-1,0,1)
            if b==1:
                witness=list(map(int,path.read_text().split()))
                assert witness[:k]==seq[j][:k] and audit.scan(witness)==(0,0,0)
                lo[j]=audit.extend(seq[j],witness,k)
            elif b==0:
                hi[j]=k
            assert lo[j]<hi[j]
            tried.add((j,k))
            tests.append(dict(case=i,side=sides[j],k=k,answer=b,nodes=n,cache=m,
                              attempts=x,pruned=y,shadow=z,low=lo[j],high=hi[j]))
        return dict(case=i,original=line['relative'],relative=relation(lo,hi),
                    stock_last_live=lo[0],stock_first_dead=hi[0],
                    new_last_live=lo[1],new_first_dead=hi[1]),tests
    tasks=[r for r in sample if r['relative']=='unknown']
    info=dict(tool=sha(judge),source=sha(record),code=sha(__file__),jobs=jobs,capacity=budget,bound=steps)
    (dest/'config.json').write_text(json.dumps(info,indent=2)+'\n')
    outcomes=[]
    effort=[]
    with ThreadPoolExecutor(jobs) as pool:
        for response,history in pool.map(process,tasks):
            outcomes.append(response)
            effort.extend(history)
            if len(outcomes)%5==0 or len(outcomes)==len(tasks):
                print(len(outcomes),len(tasks),Counter(r['relative'] for r in outcomes),flush=True)
    if effort:write(dest/'effort.csv',effort)
    if outcomes:write(dest/'labels.csv',outcomes)
    print('records',len(effort),'work',sum(r['nodes'] for r in effort),flush=True)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    parser=argparse.ArgumentParser()
    parser.add_argument('study', choices=CASES)
    parser.add_argument('--jobs', type=int, default=2)
    parser.add_argument('--budget', type=int, default=160000)
    parser.add_argument('--steps', type=int, default=6)
    a=parser.parse_args()
    assert 0<a.jobs<=16 and min(a.steps,a.budget)>0
    perform(a.study,a.jobs,a.budget,a.steps)
