"""Read the existing field archive in place. Print aggregate diagnostics only."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import lifeline
import solver

PREFIX='a72bc3079f936b3a41a0628fa7d2bacd3a1e4595:verification/field/20261227/'


def load():
    m=json.loads(subprocess.check_output(['git','show',PREFIX+'manifest.json'],cwd=ROOT))
    totals=Counter()
    games={}
    for segment in m['segments']:
        name='runs/'+segment['folder']+'/对局.jsonl'
        raw=subprocess.check_output(['git','show',PREFIX+name],cwd=ROOT)
        if hashlib.sha256(raw).hexdigest()!=m['files'][name]['sha256']:
            raise ValueError('field digest mismatch')
        events=list(map(json.loads,raw.splitlines()))
        totals.update(e['event'] for e in events)
        if segment['level']==2:
            games.setdefault(segment['game'],[]).extend(events)
    print('segments',len(m['segments']),'events',sum(totals.values()),'requests',totals['request'],
          'answers',totals['answer'],'accepted',totals['accepted'])
    return games


def main():
    for game,events in load().items():
        def match(e,action,item):
            return e['event']=='rescue' and e['action']==action and e['item']==item
        def until(i,item):
            j=next(j for j in range(i+1,len(events)) if match(events[j],'try',item))
            return events[i+1:j]
        print('game',game,'confirmed',[(e['step'],e['item']) for e in events
              if e['event']=='rescue' and e['action']=='applied'])
        for i,e in enumerate(events):
            if match(e,'applied','撤回'):
                window=until(i,'洗牌')
                p=next(v for v in window if v['event']=='plan')['situation']
                s=solver.Situation(**{**p,'tiles':[solver.Tile(**x) for x in p['tiles']]})
                print('post-undo known routes',len(lifeline.routes(s)),'held',s.held>=0,
                      'accepted before shuffle attempt',sum(v['event']=='accepted' for v in window))
            if match(e,'applied','洗牌'):
                print('accepted before revival attempt',
                      sum(v['event']=='accepted' for v in until(i,'复活')))


if __name__=='__main__':
    main()
