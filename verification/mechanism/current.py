"""Can current public clearance distinguish the retrospective alternatives?

This diagnostic passes only the decision frame to the evaluator. It never
predicts the new faces, nor uses a future confirmation to select which dim
tiles to trust. The retrospective comparison is a separate join by option rank.
"""
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
import json
import subprocess
import sys
from evidence import HERE,WORK,read_recent,digest,save,before_change
from retained import command
from known import EXE,replay,result,blocks


def graph(plan,kind):
    s=plan['situation']
    assert not any(s['out']) and not s['mixed']
    positions = {i:(t['x'],t['y'],-t['z']) for i,t in enumerate(s['tiles'])}
    rejected = set()
    for j in sorted(positions,key=lambda j:positions[j][2]):
        tile = s['tiles'][j]
        if tile['kind']<0 or (not tile['lit'] and
             (kind=='lit' or any(blocks(positions[k],positions[j]) for k in rejected))):
            rejected.add(j)
    n=len(s['bar'])
    rows=[((-1000-12*j,0,-9999),k) for j,k in enumerate(s['bar'])]
    ids={}
    for j,p in sorted(positions.items(),key=lambda v:v[1][2]):
        if j in rejected:continue
        above=sum(blocks(q,p) for q,k in rows)
        if s['tiles'][j]['lit']:assert above==0
        ids[j]=len(rows)
        rows.append((p,s['tiles'][j]['kind']))
    for ((x,y,d),_),((u,v,h),_) in combinations(rows,2):
        assert d!=h or max(abs(x-u),abs(y-v))>=8
    return rows,ids


def evaluate(job):
    rows,order,cap = job
    replay(rows,order,6)
    line=subprocess.check_output([EXE],input=command(rows,cap,0,order,bits=17,budget=2000000),text=True)
    if line.startswith('excluded '):return -1
    if line.startswith('unknown '):return None
    r=result(line,rows,cap)
    assert list(map(int,line.split()[7:7+len(order)]))==order
    return r['groups']


def analyze(plan,mode,pool):
    s=plan['situation']
    rows,ids=graph(plan,mode)
    hand=len(s['bar'])
    legal = {j for j,t in enumerate(s['tiles']) if t['lit'] and (hand<6 or s['bar'].count(t['kind'])==2)}
    rank={(x[0] if isinstance(x,list) else x['tile']):r+1 for r,x in enumerate(plan['answer']['options'])}
    assert legal<=rank.keys()
    ordered = sorted(legal,key=rank.get)
    values={rank[j]:[] for j in ordered}
    jobs=[(rows,list(range(hand))+[ids[j]],cap) for j in ordered for cap in range(7)]
    for z,v in enumerate(pool.map(evaluate,jobs)):
        values[rank[ordered[z//7]]].append(v)
    return dict(tiles=len(ids),fog=len(s['fog']),by_option=values)


def main():
    assert sys.platform=='win32' and __debug__
    ref=WORK/'turns.json'
    targets=json.loads(ref.read_bytes())
    original=HERE/'results'/'audit'/'turns.json'
    assert digest(original)=='399b39d8a52c3da05d8fa887e78e7f207e7da4b2af9abcbafdb82b2a9100879b'
    assert targets['games']==json.loads(original.read_bytes())['games']
    source = json.loads((WORK/'knownFull.json').read_bytes())
    assert digest(EXE)==source['build']['exe']
    summary=dict(joins=digest(ref),source=digest(HERE/'current.py'),bits=17,budget=2000000,jobs=16,results=[])
    games=read_recent()
    with ThreadPoolExecutor(16) as pool:
        for i,step,cap in [(2,147,2),(3,81,3),(3,91,6),(4,104,3)]:
            event=next(e for e in before_change(games[i]) if e['step']==step)
            row = dict(game=i,step=step)
            for mode in ('lit','visible'):
                row[mode]=analyze(event,mode,pool)
            after=targets['games'][str(i)][str(cap)]
            assert after['steps']==step and after['actual']['rank']==1
            row['reference_ranks']=after['ranks']
            for mode in ('lit','visible'):
                values=row[mode]['by_option']
                assert len(values)==after['legal']
                print(i,step,mode,'unknown',sum(x is None for u in values.values() for x in u),
                      'top',values[1],'kept',[values[j] for j in after['ranks']],flush=True)
            summary['results'].append(row)
    save('current',summary)


if __name__=='__main__':
    main()
