"""Replay the intersection of two complete public deployments until their first
disagreement. Compare a one-tap substitution, a different tail and both. Never
read proof outcomes to change either action.
"""
from pathlib import Path
from collections import Counter
import os
import argparse
import subprocess
import json
from run import BASE,sha,rows
from record import ROOT,readset,write


def analyze(dst,a,b,games1,games2,cases):
    boundary={}
    if a=='pilot24/vs16000n3':
        boundary={int(r['case']):int(r['hi']) for r in rows(ROOT/'44-reachability'/'ledger.csv')
                  if r['result']=='lost'}
    data=[];groups={}
    for i,r in sorted(cases.items()):
        s,t=games1[i],games2[i]
        assert s['n']==t['n']==r['n'] and s['steps']==r['base'] and t['steps']==r['trial']
        assert s['path']==r['basepath'] and t['path']==r['trialpath']
        n=int(r['n'])
        diff=int(r['after'])
        assert 0<=diff<min(int(s['steps']),int(t['steps'])) and r['old_tile']!=r['new_tile']
        assert all(diff<int(r[z])<=n for z in ('first_only','later_only'))
        gain=int(t['win'])-int(s['win'])
        first=int(int(r['first_only'])==n)-int(s['win'])
        late=int(int(r['later_only'])==n)-int(s['win'])
        if i in boundary:
            assert not gain or diff<boundary[i]
            assert first<=0 or diff<boundary[i]
        reason='unsupported' if r['supported']=='0' else 'wide' if int(r['known'])>64 else (
            'budget' if r['limit']=='1' else 'early' if int(r['tray'])<3 else
            'six' if r['tray']=='6' else 'other')
        deep=int(r['new_seven'])>int(r['old_seven'])
        guaranteed=int(r['new_bright'])>int(r['old_bright'])>=0
        data.append(dict(**r,reason=reason,delta=gain,first_delta=first,later_delta=late,
                         until_lost=boundary[i]-diff-1 if i in boundary else ''))
        for group in ('all',reason,'tray'+r['tray'],'more' if deep else 'equal' if r['old_seven']==r['new_seven'] else 'fewer'):
            c=groups.setdefault(group,Counter())
            c.update(cases=1,same_type=r['old_suit']==r['new_suit'],gain=gain>0,cost=gain<0,first_gain=first>0,first_cost=first<0,
                     later_gain=late>0,later_cost=late<0,deeper=deep,more_bright=guaranteed,
                     at_boundary=i in boundary and diff+1==boundary[i],comparisons=int(r['verified']))
    write(dst/'first.csv',data)
    summary=[dict(group=k,**v) for k,v in groups.items()]
    write(dst/'audit.csv',summary)
    print(*summary[:2],sep='\n',flush=True)


def main(a):
    left={'space':'screen-a/stockroom1p0c0','public':'screen-a/vs16000n3',
          None:'pilot24/vs16000n3'}[a.screen]
    _,base,games=readset(left)
    _,other,trial=readset(a.arm)
    assert base['manifest']==other['manifest'] and games.keys()==trial.keys()
    assert base['dataset']==('screen16' if a.screen else 'pilot')
    dest=a.dest
    dest.mkdir(parents=True,exist_ok=False)
    comparison='win' if a.flips_only else 'path'
    ids=sorted(i for i,r in games.items() if r[comparison]!=trial[i][comparison])
    assert ids
    (dest/'ids').write_text(''.join(f'{i}\n' for i in ids))
    env={k:v for k,v in os.environ.items() if not k.startswith('STUDY_')}
    env.update({k:str(v) for k,v in other['parameters'].items() if k.startswith('STUDY_')})
    ref=base['parameters']
    for entry in (base,other):
        for opt,field in [('STUDY_HEIGHT','height'),('STUDY_AGENT','agent'),('STUDY_SWITCH','switch')]:
            if opt in entry['parameters']:assert entry[field]==sha(entry['parameters'][opt])
    subprocess.run([a.exe,BASE/base['dataset'],dest/'ids',dest/'raw.csv',str(a.jobs),
                    ref['STUDY_AGENT'],ref['STUDY_HEIGHT'],a.screen or 'public'],env=env,check=True)
    cases={int(r['case']):r for r in rows(dest/'raw.csv')}
    assert list(cases)==ids
    analyze(dest,left,a.arm,games,trial,cases)
    report=dict(base=left,challenger=a.arm,source=base['results'],test=other['results'],
                inputs=base['manifest'],exe=sha(a.exe),changed=len(ids),comparison=comparison,data=sha(dest/'first.csv'))
    (dest/'divergence.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('arm')
    p.add_argument('dest',type=Path)
    p.add_argument('--jobs',type=int,default=4)
    p.add_argument('--exe',type=Path,default=BASE/'diverge.exe')
    p.add_argument('--screen',choices=['space','public'])
    p.add_argument('--flips-only',action='store_true')
    main(p.parse_args())
