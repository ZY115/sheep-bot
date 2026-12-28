"""Post-game checks only. Solver sessions have already exited.

Do not export private traces (.local files), per-tile actions or frames.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import random
from run import sha, BASE
from diagnose import check_path
from recorded_check import audit
from scan_layers import differences


SOURCE=Path(__file__).resolve().parents[1]/'blind'/'round234.json'


def parse(query):
    data=query.splitlines()
    origin=next(i for i,x in enumerate(data) if x.startswith('tiles '))
    count=int(data[origin].split()[1])
    steps=data[origin+count+1].split()
    assert steps[0]=='past'
    return int(steps[1]),[tuple(map(int,x.split())) for x in data[origin+1:origin+1+count]]


def verify(name,deck,output,index,exe):
    p=BASE/name
    log=json.loads(p.with_suffix('.json').read_text(encoding='utf8'))
    saved=json.loads(p.with_suffix('.local').read_text(encoding='utf8'))
    assert log['source']==sha(SOURCE) and log['exe']==sha(exe)
    assert name.split('/')[-1]==log['policy']
    card_ids=saved['actions']
    won=int(log['result']=='won')
    assert won==int(log['device']=='won')==int(log['remaining']==log['bar']==0)
    assert len(card_ids)==log['steps']==log['accepted']==len(deck)-log['remaining']
    assert hashlib.sha256(json.dumps(card_ids).encode()).hexdigest()==log['path']
    all_cards=deck[:]
    random.Random(7183801+index).shuffle(all_cards)
    pos={r[0]:i for i,r in enumerate(all_cards)}
    full=[(x,y,-z,t) for _,x,y,t,z in all_cards]
    taps=[pos[i]for i in card_ids]
    check_path(full,taps,won)
    assert len(saved['frames'])==log['requests']
    first={}
    searches=[]
    for query,answer in saved['frames']:
        n,obs=parse(query)
        assert 0<=n<=len(card_ids)
        first.setdefault(n,obs)
        if any(r and r[0].isdecimal() and int(r.split()[3])>0 for r in answer.splitlines()):
            searches.append(n+1)
    assert len(searches)==log['searches']
    tally=Counter()
    for n,obs in first.items():
        left=set(card_ids[:n])
        actual={}
        for j,x,y,t,z in deck:
            if j not in left:actual[x,y]=max(-z,actual.get((x,y),-10000))
        tally.update(differences(obs,actual,area=1))
    if not won and output:
        (output/f'{index}.txt').write_text(''.join('%d %d %d %d\n'%t for t in full))
        with (output/f'{index}.taps.csv').open('x',newline='') as f:
            w=csv.writer(f)
            w.writerow(['case','after','step','tile','judge'])
            start=0
            for k,t in enumerate(taps):
                if k in first:start=k
                x,y,_,_=full[t]
                tile=next(j for j,r in enumerate(first[start]) if r[-1] and (r[0],r[1])==(x,y))
                w.writerow([index,start,k+1,tile,t])
    summary={k:v for k,v in log.items() if k not in ('weights','stopped','layer_options','source','exe')}
    summary.setdefault('corrections',0)
    summary['minimum_area']=log.get('layer_options',{}).get('area')
    summary.update(verified=1,search_at=' '.join(map(str,searches)),observations=len(first))
    tally['remaining_errors']=tally.pop('remaining')
    return card_ids,dict(case=index,name=name,**summary,**tally)


def main(a):
    cards=json.loads(SOURCE.read_text())['cards']
    a.dir.mkdir(exist_ok=False)
    checks=[]
    failed=[]
    original=None
    references={}
    for i,job in enumerate(a.traces):
        moves,info=verify(job,cards,a.dir,i,a.exe)
        if info['result']!='won':failed.append(i)
        if original is None:original=moves
        info['first_difference']=next((j+1 for j,(x,y) in enumerate(zip(moves,original)) if x!=y),None)
        reference,prior=references.setdefault(info['policy'],(job,moves))
        info['policy_control']=reference
        info['policy_difference']=next((j+1 for j,(x,y) in enumerate(zip(moves,prior)) if x!=y),None)
        print(info['name'],info['result'],len(moves),info['first_difference'],
              info['errors'],info['gained'],info['lost'],flush=True)
        checks.append(info)
    with (a.dir/'checked.csv').open('x',newline='')as f:
        w=csv.DictWriter(f,list(checks[0]))
        w.writeheader()
        w.writerows(checks)
    if failed and a.judge:
        (a.dir/'ids').write_text(''.join(str(t)+'\n'for t in failed))
        audit(a.judge,a.dir,2)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('exe',type=Path)
    p.add_argument('dir',type=Path)
    p.add_argument('traces',nargs='+')
    p.add_argument('--judge',type=Path)
    main(p.parse_args())
