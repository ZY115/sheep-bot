"""Read-only audit of live-174. This program does not feed data to training."""
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'verification/blind/holdout/live-174')]
from verify import load, check_trace, check_layout
from world import Spot, Layout, World, overlap
from solver import push


def key(c):
    return c['x'],c['y'],c['kind']


def audit():
    meta,data=load()
    moves=check_trace(meta,data)
    left=check_layout(data,moves).copy()
    obs={(v['segment'],v['seq']):v['situation'] for v in data['observations.json']}
    past=Counter()
    discrepancy=[]
    events=data['reference.json']
    last=data['layouts.json'][1]
    tracker=World(Layout([], [Spot(**p) for p in last['spots']]))
    tracker.bar=list(meta['segments'][1]['bar'])
    tracker.taken=134
    eye=SimpleNamespace(cell=lambda f:(f.x,f.y))
    for event in events:
        stage=event['segment']
        step=event['step']
        if event['event']=='accepted':
            face=event['face']
            left.remove(min((c for c in left if key(c)==key(face)),key=lambda c:c['level']))
            past[key(face)]+=1
            if stage==3:
                tracker.take(*key(face))
                tracker.bar=push(tracker.bar,face['kind'])
                assert tracker.bar==event['bar']
            continue
        if event['event']!='plan':
            continue
        v=obs[stage,event['seq']]
        assert Counter((x,y,t) for x,y,z,t in v['past'])==past
        bright=set(map(key,event['faces']))
        actual={key(c) for c in left if not any(
            a['level']<c['level'] and overlap(key(a),key(c)) for a in left)}
        front={key(min((a for a in left if key(a)[:2]==key(c)[:2]),key=lambda a:a['level'])) for c in left}
        dim={(d['col'],d['row'],d['kind']) for d in event['dims'] if d['kind']>=0}
        remembered={key(t) for t in v['tiles'] if not t['lit'] and t['kind']>=0}
        if actual!=bright or dim-front or remembered-front:
            discrepancy.append((stage,step,actual-bright,bright-actual,dim-front,remembered-front))
        if stage==3:
            before=set(tracker.layout.spots)
            n=tracker.conflicts
            tracker.see(eye,SimpleNamespace(faces=[SimpleNamespace(**f) for f in event['faces']]))
            if tracker.conflicts!=n:
                print('Reconstructed update after',step,'removed',before-set(tracker.layout.spots))
    assert not left and tracker.conflicts==1
    assert Counter(tuple(vars(x).values()) for x in tracker.layout.spots)==Counter(
        tuple(vars(Spot(**c)).values()) for c in data['layouts.json'][-1]['spots'])
    print('All plan histories agree. Final reconstructed layout matches.')
    print('segment, after, missing bright, extra bright, mismatched dims, extra remembered')
    for x in discrepancy:
        if x[0]==3 or x[0]==2 and x[1]>=130:
            print(*x)


if __name__=='__main__':
    audit()
