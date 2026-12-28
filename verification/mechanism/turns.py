"""At a fixed recorded branch, which visible choices preserve the retrospective goal?

Use location confirmation for the replay. The reporting layer discards coordinates,
specific identities, observation vectors, and routes.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import subprocess
import json
import sys
from evidence import HERE,WORK,digest,read_recent,before_change,partial,read_state,save
from retained import command,trace
from known import result,replay,EXE,blocks


def branch(spec):
    rows,order,goal,t,j = spec
    path = order+[j]
    hand,groups,peak = replay(rows,path,6)
    raw = subprocess.check_output([EXE],input=command(rows,t,goal,path,bits=19,budget=10000000),text=True)
    if raw.startswith('excluded '):return False
    found = result(raw,rows,t)
    assert found['status']=='found' and found['groups']==goal
    assert list(map(int,raw.split()[7:7+len(path)]))==path
    return True


def query(pool,g,events,entry,t):
    goal=entry['goal_groups']
    before=entry['keep']
    p = next(e for e in before_change(events) if e['step']==before)
    old,lit=read_state(p['situation'])
    actual,_=trace(events,g)
    assert set(actual[:before])==set(old)
    s = p['situation']
    # A reconstructed map may predict a bright tile missing from the frame.
    # Do not silently use an additional later label or a dim tile as a candidate.
    ready = {q for q in g.keys()-old.keys() if all(not blocks(x,q) or x in old for x in g)}
    assert lit.keys()<=ready
    rows = sorted(g.items(),key=lambda v:(v[0][2],v[0][1],v[0][0]))
    ids = {pos:j for j,(pos,k) in enumerate(rows)}
    position = {q[:2]:q for q in lit}
    clear = Counter(s['bar'])
    order = [ids[q] for q in actual[:before]]
    tray,groups,peak = replay(rows,order,6)
    assert tray==len(s['bar'])
    assert actual[before] in lit
    legal = [q for q in lit if tray<6 or clear[lit[q]]==2]
    assert actual[before] in legal
    results = dict(zip(legal,pool.map(branch,((rows,order,goal,t,ids[q]) for q in legal))))
    assert not results[actual[before]]
    features = {}
    rank = {option[0] if isinstance(option,list) else option['tile']:k+1
            for k,option in enumerate(p['answer']['options'])}
    for j,v in enumerate(s['tiles']):
        if not v['lit']:continue
        q = position[v['x'],v['y']]
        if q not in results:continue
        features[q] = dict(stock=clear[lit[q]],pile=v['pile']>0,rank=rank.get(j),
                           choice=j==p['answer']['line'][0])
    assert len(features)==len(legal) and all(k in features for k in results)
    lead = sorted((u for u in legal if results[u]),key=lambda u:features[u]['rank'] or 9999)
    answer = dict(steps=before,tray=tray,goal=goal,finish_cap=t,bright=len(lit),missing=len(ready)-len(lit),
                  legal=len(legal),admit=len(lead),actual=features[actual[before]],remaining_by_stock=[
                      [sum(features[u]['stock']==z for u in legal),sum(features[u]['stock']==z for u in lead)]
                      for z in range(3)],
                  remaining_by_pile=[sum(features[u]['pile'] for u in legal),sum(features[u]['pile'] for u in lead)],
                  ranks=[features[u]['rank'] for u in lead])
    return answer


def main():
    assert sys.platform=='win32' and __debug__
    a=WORK/'retained.json'
    b=WORK/'knownFull.json'
    prior=json.loads(a.read_bytes())
    base=json.loads(b.read_bytes())
    assert prior['evidence']==digest(b) and digest(EXE)==base['build']['exe']
    assert digest(HERE/'retained.py')==prior['src'] and digest(HERE/'known.py')==base['source']
    games=read_recent()
    graphs,_=partial(games)
    out=dict(source=digest(HERE/'turns.py'),prior=digest(a),bits=19,nodes=10000000,jobs=16,games={})
    with ThreadPoolExecutor(16) as pool:
        for i,limits in [(2,[2,6]),(3,[3,6]),(4,[3,6])]:
            out['games'][i]={}
            for t in limits:
                test=prior['games'][str(i)]['tests'][str(t)]
                report=query(pool,graphs[i],games[i],test,t)
                print(i,report,flush=True)
                out['games'][i][t]=report
    save('turns',out)


if __name__=='__main__':
    main()
