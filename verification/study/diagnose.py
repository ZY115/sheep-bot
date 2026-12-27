"""Join score traces with post-hoc, independently checked reachability.

The same log reader handles whole games and fixed-prefix counterfactuals.
A forced replay is never counted as a completed game by this program.
"""
import argparse
from collections import Counter,defaultdict
import csv
from itertools import groupby,zip_longest
from pathlib import Path
import json
from run import BASE,indexed,rows,sha
from record import write

def check_path(deck,path,won):
    n=len(deck)
    last=[(i,x,y,z) for i,(x,y,z,k) in enumerate(deck)]
    parents=[sum(1<<j for j,a,b,h in last if h>z and abs(x-a)<8 and abs(y-b)<8)
             for i,x,y,z in last]
    left=(1<<n)-1
    cnt=Counter()
    for i in path:
        assert left&(1<<i) and not left&parents[i]
        left^=1<<i
        t=deck[i][3]
        cnt[t]=(cnt[t]+1)%3
        assert sum(cnt.values())<=6
    if won:assert left==0 and sum(cnt.values())==0
    else:
        assert sum(cnt.values())==6
        assert all(cnt[a[3]]!=2 for i,a in enumerate(deck) if left>>i&1 and not left&parents[i])


def proof(case,judge,reference,manifest,folder):
    file=folder/f'{case}.txt'
    assert sha(file)==manifest['sha256']
    deck=[tuple(map(int,line.split())) for line in file.read_text().splitlines()]
    taps=rows(reference/f'{case}.taps.csv')
    actual=[int(r['judge']) for r in taps]
    check_path(deck,actual,judge['status']=='won')
    k=int(judge['lo'])
    assert len(deck)==int(judge['n']) and len(taps)==int(judge['steps'])
    if k>=0:
        path=list(map(int,(judge['dir']/f'{case}.witness').read_text().split()))
        assert actual[:k]==path[:k]
        check_path(deck,path,True)
    labels=defaultdict(dict)
    for r in rows(judge['dir']/f'{case}.labels.csv'):
        xy=r['x'],r['y']
        assert xy not in labels[r['after']]
        assert deck[int(r['judge'])][:2]==tuple(map(int,xy))
        labels[r['after']][xy]=r
    after={r['after']:r for r in reversed(taps)}
    return taps,after,labels


def frames(file):
    with file.open(newline='') as f:
        for at,batch in groupby(csv.DictReader(f),key=lambda r:r['after']):
            q=list(batch)
            obs=[r for r in q if r['round']=='0']
            second=[r for r in q if r['round']=='1']
            assert len(obs) and (not second or len(second)==len(obs))
            assert int(obs[0]['seed'])==1+int(at)
            yield at,obs,second


def audit(frame,reviewed,labels,arm):
    inc=Counter()
    for rd,group in enumerate((frame,reviewed)):
        if not group:continue
        r=group[0]
        assert int(r['arm'])==arm and int(r['round'])==rd
        assert int(r['budget'])==(960 if rd else 240) and r['hard']=='10'
        assert len(group)==len(labels)
        has=r['engine']=='1'
        assert all(g['view']==r['view'] and g['final']==r['final'] for g in group)
        if has:
            inc['trees']+=1
            inc['paired']+=int(r['paired'])
            inc['proof']+=int(r['proven'])
        if rd:inc['reviews']+=1
        for g in group:
            u=labels[g['x'],g['y']]
            assert g['slot']==u['tray'] and g['legal']==u['legal']
            visits,reserved,free=map(int,(g['runs'],g['reserved'],g['free']))
            keep=int(g['keep'])
            inc['visits']+=visits
            inc['review_visits']+=visits*rd
            if not has:
                inc['shortcut_counts']+=visits
                continue
            assert reserved+free==visits and free>=0 and reserved in (0,1)
            if not arm&2:assert not reserved
            if not keep:assert not visits
            if keep:
                can,all_deals=map(int,(g['compatible'],g['offers']))
                assert 0<=can<=all_deals and all_deals>0
                inc['reserved']+=reserved
                inc['free']+=free
                inc['offers']+=all_deals
                inc['incompatible']+=all_deals-can
                inc['kept']+=1
                inc['never']+=visits==0
                assert r['paired']=='0' or can==all_deals
                if arm&2 and can==all_deals and r['proven']=='0':
                    assert reserved,(arm,g)
    return inc


KEYS='view seed slot layout worlds p05 p50 p95 mean budget hard'.split()
def compare(obs,base):
    assert all(obs[0][k]==base[0][k] for k in KEYS)
    assert len(obs)==len(base)
    for r,s in zip(obs,base):
        assert all(r[k]==s[k] for k in ['tile','x','y','z','kind','legal','rank','prior','pre'])


def facts(frame,reviewed,labels,tap,boundary):
    by={r['tile']:r for r in frame}
    r=frame[0]
    status={k:int(labels[g['x'],g['y']]['status']) for k,g in by.items() if g['legal']=='1'}
    chosen=r['final']
    if tap:
        assert chosen in status and tap['tile']==chosen
        assert labels[by[chosen]['x'],by[chosen]['y']]['judge']==tap['judge']
    if not status:assert chosen=='-1'
    else:assert chosen in status
    ok=[by[t] for t,v in status.items() if v==1]
    known=all(v!=-1 for v in status.values())
    retained=[g for g in ok if int(g['keep'])]
    tree=r['engine']=='1'
    played=by.get(chosen,{})
    out=Counter(snapshots=1,decisions=int(bool(status)),
                ambiguous=int(not known),live_actions=len(ok),actions=len(status),
                unknown_actions=sum(v==-1 for v in status.values()),
                proved_dead=int(known and status and not ok or 0),
                critical=int(boundary),width_changes=int(any(g['reason']=='width' for g in frame)))
    gain=lambda fld:int(status.get(r[fld],-1)==1)
    if ok:
        out['playable']=1
        out['selected_unknown']=int(status.get(chosen,-1)<0)
        out['selected_live']=gain('final')
        out['selected_dead']=int(status.get(chosen,-1)==0)
    if ok and known:
        out.update(full=1,full_live=len(ok),full_kept=len(retained),
                   full_kept_any=int(bool(retained)),full_kept_none=int(not retained),
                   best=gain('top'),before=gain('ahead'),protected=gain('guard'),final=gain('final'),
                   full_selected_dead=1-gain('final'),
                   lost_width=sum(g['reason']=='width' for g in ok),
                   lost_hit=sum(g['reason']=='hit' for g in ok),
                   lost_dup=sum(g['reason']=='duplicate' for g in ok),
                   full_rank=sum(int(g['rank'])>0 for g in ok),
                   full_tree_live=len(ok)*int(tree),full_tree_kept=len(retained)*int(tree),
                   rank_kept=sum(int(g['rank'])>0 for g in retained),
                   candidate_error=int(bool(retained) and not gain('top') and tree),
                   guard_saves=int(gain('guard') and not gain('ahead')),
                   guard_cost=int(gain('ahead') and not gain('guard')),
                   review_saves=int(gain('final') and not gain('guard')),
                   review_cost=int(gain('guard') and not gain('final')))
    reason=played.get('reason','-')
    detail=dict(view=r['view'],tile=chosen,rank=played.get('rank',0),why=reason,top=r['top'],
                guard=r['guard'],live=len(ok),retained=len(retained),unknown=out['unknown_actions'],
                final=status.get(chosen,-1),pre=status.get(r['top'],-1),after_protect=status.get(r['guard'],-1),
                slot=r['slot'],moves=len(status),review=int(bool(reviewed)),kept=played.get('keep','0'),
                win=played.get('win','0'),value=played.get('value','0'),runs=played.get('runs','0'),engine=int(tree),
                proof=r['proven'],chosen_visits=played.get('runs','0'),all_visits=sum(int(g['runs']) for g in frame),
                viable_visits=sum(int(g['runs']) for g in ok),stage='?')
    return out,detail

def process(target,tag,judge_tag,reference_tag=None,prior=None,dataset='dev',limit=0):
    folder=BASE/dataset
    trace=BASE/tag
    judge=BASE/judge_tag
    game=indexed(trace/'games.csv')
    manifest=indexed(folder/'manifest.csv')
    ref=BASE/(reference_tag or tag)
    forced=bool(reference_tag)
    control=indexed(ref/'games.csv')
    info=json.loads((trace/'meta.json').read_text())
    assert bool(info['settings'].get('STUDY_FOLLOW'))==forced
    arm=int(info['settings']['STUDY_ROOT'])
    trials=indexed(judge/'cases.csv')
    if prior:
        for other_tag in prior.split(','):
            for i,r in indexed(BASE/other_tag/'cases.csv').items():
                old=trials[i]
                assert int(old['lo'])<int(r['hi']) and int(old['hi'])>int(r['lo'])
                if (int(r['hi'])-int(r['lo']),int(r['unknown']))<(int(old['hi'])-int(old['lo']),int(old['unknown'])):
                    trials[i]={**r,'dir':BASE/other_tag}
    assert game.keys()==control.keys()==trials.keys()
    target.mkdir(exist_ok=False,parents=True)
    summaries=[]
    boundaries=[]
    cuts=[];all_totals=Counter();critical=Counter();full=[]
    with (target/'frames.csv').open('w',newline='') as f:
        writer=None
        for idx,i in enumerate(sorted(game)[:limit or len(game)]):
            ad=trials[i]
            ad.setdefault('dir',judge)
            taps,played,labels=proof(i,ad,ref,manifest[i],folder)
            if forced:
                assert sha(trace/f'{i}.taps.csv')==sha(ref/f'{i}.taps.csv')
                assert all(game[i][k]==control[i][k] for k in ['steps','looks','path'])
            control_frames=iter(frames(ref/f'{i}.roots.csv')) if forced else None
            hist=Counter();first=-1
            batch=frames(trace/f'{i}.roots.csv')
            for at,frame,reviewed in batch:
                if forced:
                    a,b,c=next(control_frames)
                    assert a==at
                    compare(frame,b)
                    if reviewed and c:compare(reviewed,c)
                    if b[0]['final']!=frame[0]['final']:
                        hist['changed']+=1
                        if first==-1:first=int(at)+1
                hist.update(audit(frame,reviewed,labels[at],arm))
                k=int(at)
                is_loss=k+1==int(ad['boundary'])
                delta,row=facts(frame,reviewed,labels[at],None if forced else played.get(at),is_loss)
                hist.update(delta)
                row.update(case=i,after=at,stage=3*k//int(game[i]['n']),anchor=int(is_loss))
                if is_loss:
                    assert row['live']>0
                    if not forced:assert row['final']==0
                    critical.update(delta)
                    cuts.append(row)
                if writer is None:
                    writer=csv.DictWriter(f,fieldnames=list(row));writer.writeheader()
                writer.writerow(row)
            if forced:assert next(control_frames,None) is None
            assert hist['snapshots']==int(game[i]['looks'])
            assert hist['reviews']==int(game[i]['review'])
            assert hist['visits']==int(game[i]['visits_incl_review']),(i,hist['visits'],game[i])
            assert hist['visits']==hist['free']+hist['reserved']+hist['shortcut_counts']
            s=int(ad['boundary'])
            blocked=int(ad['status']=='lost' and not hist['critical'])
            if ad['status']=='lost':
                pos=taps[s-1]
                assert blocked==(int(pos['after'])!=s-1)
            hist.update(in_burst=blocked,unresolved=int(ad['status']=='unknown'))
            boundaries.append(dict(case=i,status=ad['status'],lo=ad['lo'],hi=ad['hi'],
                                   lost_at=s,burst=blocked,judge=ad['dir'].name))
            all_totals.update(hist)
            summaries.append(dict(case=i,group=manifest[i]['group'],first_changed=first,**hist))
            if idx%80==79:print(tag,idx+1,flush=True)
    fields=set.union(*(set(r) for r in summaries))-{'case','group','first_changed'}
    write(target/'bycase.csv',[dict(case=r['case'],group=r['group'],first_changed=r['first_changed'],
                                  **{k:r.get(k,0) for k in sorted(fields)}) for r in summaries])
    write(target/'boundary.csv',boundaries)
    if cuts:write(target/'critical.csv',cuts)
    result=dict(trace=tag,reference=ref.name,forced=forced,judge=judge.name,prior=prior,arm=arm,
                all=dict(all_totals),critical=dict(critical),n=len(summaries),
                meta=sha(trace/'meta.json'),frames=sha(target/'frames.csv'))
    (target/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(tag,dict(all_totals),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('target')
    p.add_argument('trace')
    p.add_argument('judge')
    p.add_argument('--reference')
    p.add_argument('--prior')
    p.add_argument('--dataset',default='dev')
    p.add_argument('--limit',type=int,default=0)
    o=p.parse_args()
    process(BASE/o.target,o.trace,o.judge,o.reference,o.prior,o.dataset,o.limit)
