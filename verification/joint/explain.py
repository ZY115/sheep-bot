"""Reproduce the first divergence between the joint tree and its carry control."""
from concurrent.futures import ProcessPoolExecutor
import csv
from collections import Counter
import hashlib
import json
from types import SimpleNamespace
from unittest.mock import patch

from joint_data import WORK, BITS, public, rows, sha
import arena
from agent import Planner


def read(name):
    return list(csv.DictReader((WORK/name/'games.csv').read_text().splitlines()))


def replay(job):
    suffix,row,expected,original=job
    cfg=json.loads((WORK/('joint'+suffix)/'meta.json').read_text())['args']
    assert cfg['version']=='search' and cfg['mode']=='broad'
    arena.initialize(SimpleNamespace(**cfg))
    events=[]
    scores=[]
    raw=Planner.raw
    pick=Planner.choose
    def listen(self,s,stock,base,steps):
        act,details=raw(self,s,stock,base,steps)
        scores.append((base,act,*details))
        return act,details
    def choose(self,s,stock,a,item,first,steps,log):
        choice=pick(self,s,stock,a,item,first,steps,log)
        if choice is not None and not events:
            alt,tile=choice
            base,act,old,q,n,both,deep=scores[-1]
            def describe(name,index):
                if name and name!='复活':return arena.CODES[name]
                k=-1-index if index<0 else s.tiles[index].kind
                return ('R' if name else 'B' if index<0 else 'P')+str(k)
            mask=sum(BITS[x] for x in stock)
            events.append(dict(set=suffix,case=row['case'],step=steps,bar=' '.join(map(str,s.bar)),
                               stock=mask,bright=sum(t.lit for t in s.tiles),base=describe(item,first),
                               joint=describe(alt,tile),before=base,after=act,score=round(old,6),
                               new_score=round(q,6),nodes=int(n),both=int(both),depth=int(deep),
                               delta=int(expected['win'])-int(original['win']),
                               view=hashlib.sha256(public(s,mask).tobytes()).hexdigest()))
        return choice
    with patch.object(Planner,'raw',listen),patch.object(Planner,'choose',choose):
        r=arena.episode(row)
    assert r['path']==expected['path'] and str(r['win'])==expected['win']
    assert len(events)==1 and events[0]['step']==int(r['edits'].split('.')[0].split('.')[0])
    cfg['mode']='carry'
    arena.initialize(SimpleNamespace(**cfg))
    other=arena.episode(row)
    assert other['path']==original['path'] and str(other['win'])==original['win']
    return events[0]


def main():
    assert __debug__ and arena.sys.platform=='win32'
    assert sha(WORK/'search.dll')=='fc973e080bef67e562204fc009f7865b1b7e4d17a415a6b26a53187f255309ab'
    assert sha(arena.paired.EXE)==arena.paired.MODEL and sha(WORK/'check/manifest.csv')==arena.MANIFEST['check']
    tasks=[]
    for suffix in ('A','R'):
        for row,j,c in zip(rows(WORK/'check'),read('joint'+suffix),read('proxy'+suffix),strict=True):
            assert row['case']==j['case']==c['case']
            if j['win']!=c['win']:
                tasks.append((suffix,row,j,c))
    with ProcessPoolExecutor(16) as pool:
        events=list(pool.map(replay,tasks))
    if events:
        with (WORK/'divergence.csv').open('x',newline='') as dst:
            writer=csv.DictWriter(dst,fieldnames=list(events[0]),lineterminator='\n')
            writer.writeheader()
            writer.writerows(events)
    print('verified paired replays',len(events),Counter((r['set'],r['delta']) for r in events))


if __name__=='__main__':
    main()
