"""Refine unresolved paired phone boundaries by exact equivalent-face pruning."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
from compare_phone import CASES, Audit, BASE, sha, rows, write

def refine(which, label, budget, capacity):
    folder = BASE/('phone-audit-'+which)
    deckdir = BASE/CASES[which][1]
    src = folder/'comparison.csv'
    exe = BASE/'exchange.exe'
    entries = rows(src)
    work = folder/label
    work.mkdir()
    summary = []
    for e in entries:
        if e['status'] != 'bounds':
            continue
        lo, hi = int(e['last_live']), int(e['first_dead'])
        i = e['case']
        deck = deckdir/(i+'.txt')
        taps = folder/(i+'.taps.csv')
        audit = Audit(deck)
        moves = [int(r['judge']) for r in rows(taps)]
        choices = set(range(lo+1, hi))
        while choices:
            k = min(choices,key=lambda v: (abs(v*2-lo-hi),-v))
            path = work/f'{i}-{k}.witness'
            command = [exe, deck, taps, str(k), str(budget), str(capacity), '1', path]
            result = subprocess.check_output(command,text=True).strip()
            a,b,n,m,x,y,z = map(int,result.split(','))
            assert k==a and b in (-1,0,1)
            if b==1:
                proof = [int(v)for v in path.read_text().split()]
                assert moves[:k]==proof[:k] and audit.scan(proof)==(0,0,0)
                lo = audit.extend(moves,proof,k)
            elif b==0:
                hi = k
            assert lo<hi
            summary.append(dict(case=i,at=k,result=b,nodes=n,memo=m,offers=x,removed=y,
                                hidden=z,lower=lo,upper=hi))
            print(i,k,b,n,lo,hi,flush=True)
            choices = {v for v in choices if lo<v<hi and v!=k}
            write(work/'queries.csv',summary)
        e.update(last_live=lo,first_dead=hi)
        if hi==lo+1:
            count = sum(audit.suit[j]==audit.suit[moves[lo]] for j in moves[:lo])%3
            e.update(status='exact',fatal=hi,delay=len(moves)-hi,hit=int(count==2),
                     held=audit.scan(moves[:lo])[1])
    write(work/'comparison.csv',entries)
    with (work/'refine.json').open('x') as f:
        json.dump(dict(engine=sha(exe),script=sha(__file__),budget=budget,
                       cache=capacity,comparison=sha(src),result=sha(work/'comparison.csv')),f,indent=2)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    p=argparse.ArgumentParser()
    p.add_argument('study',choices=CASES)
    p.add_argument('label')
    p.add_argument('--budget',type=int,default=12000000)
    p.add_argument('--capacity',type=int,default=8000000)
    args=p.parse_args()
    if not args.label.isalnum() or min(args.capacity,args.budget)<1:p.error('Bad parameters')
    refine(args.study,args.label,args.budget,args.capacity)
