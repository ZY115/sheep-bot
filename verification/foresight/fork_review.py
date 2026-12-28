"""Reproduce an illustrative first disagreement, then intervene exactly once.

These retrospective examples never enter training or model selection. Actions
from later states of the other path are never copied over. Additional salts
test the effect of changing the shuffle only, leaving the initial deck fixed.
"""
import sys
from foundation import HERE,WORK,rows,JOBS,sha,public,BITS,sha256,paired,plan48
sys.path.insert(0,str(HERE))
from paired_report import read_run
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from control import M,S,U,R,STOP,CODES,Action
from predict import action,key
from analog import gain
from types import SimpleNamespace
import control,match,shield,lifeline
import argparse,subprocess,json,csv


def fingerprint(s,stock,steps):
    items=sum(BITS[k] for k in stock)
    record=(list(public(s,items)),s.past,s.last,steps,list(s.fog),list(s.mind))
    return sha256(json.dumps(record,separators=(',',':')).encode()).hexdigest()


def features(s,act):
    if act.item:return CODES[act.item]
    i=act.pick
    k=s.tiles[i].kind if i>=0 else -1-i
    status='reserve' if i<0 or s.tiles[i].x>=1000 else 'pile' if s.tiles[i].pile>0 else 'card'
    return f'{status}:{s.bar.count(k)}'


def load(name):
    metadata,events=read_run(name)
    assert metadata['args']['dataset']=='pilot' and len(events)==1600
    defaults=match.parse([name,metadata['args']['mode']])
    config=SimpleNamespace(**vars(defaults))
    vars(config).update(metadata['args'])
    assert config.salt==0 and config.mask=='default' and not config.actor
    return config,events


def trace(cfg,row,previous):
    match.initialize(cfg)
    old=control.proposal
    amend=shield.amend
    data=[]
    score={}
    if hasattr(match.policy,'voters'):
        calc=match.policy.voters.estimate
        def estimate(*args,**kwargs):
            result=calc(*args,**kwargs)
            score.update(result)
            return result
        match.policy.voters.estimate=estimate

    def record(s,stock,used,steps,*args):
        score.clear()
        full,base=old(s,stock,used,steps,*args)
        free=Counter(control.free(s))
        hold=Counter(s.bar)
        data.append(dict(step=steps,bar=len(s.bar),pairs=sum(v==2 for v in hold.values()),
                  visible=sum(free.values()),bright_routes=sum(v+hold[k]>=3 and 3-hold[k]<=7-len(s.bar)
                  for k,v in free.items()),natural=bool(lifeline.routes(s)),
                  after_shuffle=s.mixed,available=''.join(CODES[k]for k in (M,U,S,R)if k in stock),
                  base=key(base),description=features(s,base),observation=fingerprint(s,stock,steps)))
        return full,base

    def evaluate(s,stock,a,chosen,level):
        selected,reason=amend(s,stock,a,chosen,level)
        x=data[-1]
        x.update(choice=key(selected),decision=features(s,selected),amended=reason,alternatives=len(score))
        if score:
            original=x['base'];chosen=key(selected)
            if original in score and chosen in score:
                x.update(depth=int(score[chosen][7]),cost_adjusted=round(gain(score[chosen],cfg),6),
                         legal_tools=[CODES[action(i).item]for i in (-101,-102,-103)if i in score])
        return selected,reason
    control.proposal=record;shield.amend=evaluate
    try:
        result=match.episode(row)
    finally:
        control.proposal=old;shield.amend=amend
    assert result['path']==previous['path'] and result['win']==int(previous['win'])
    return data,result


def difference(j,a,b):
    for i,(old,new) in enumerate(zip(a,b)):
        if old['observation']!=new['observation']:return None
        if old['choice']==new['choice']:continue
        if old['after_shuffle'] or -999 in (old['choice'],new['choice']):return None
        return dict(case=j,prefix=i,previous=old,proposed=new)
    return None


def one(args):
    row,cfg,site,salt=args
    cfg.salt=salt
    match.initialize(cfg)
    before=match.episode(row)
    # Apply the proposed final action after the old routing and safety rules.
    # Every future call goes back to the old policy.
    saved=shield.amend
    applied=False
    old=control.proposal
    current=-1
    def observe(s,stock,used,steps,*args):
        nonlocal current
        current=steps
        return old(s,stock,used,steps,*args)
    def intervene(s,stock,a,chosen,level):
        nonlocal applied
        original,why=saved(s,stock,a,chosen,level)
        if applied or current!=site['previous']['step']:return original,why
        if fingerprint(s,stock,current)!=site['previous']['observation']:return original,why
        assert key(original)==site['previous']['choice']
        alternative=action(site['proposed']['choice'])
        assert saved(s,stock,a,alternative,level)[0]==alternative
        applied=True
        return alternative,None
    try:
        control.proposal=observe;shield.amend=intervene
        after=match.episode(row)
    finally:
        shield.amend=saved;control.proposal=old
    assert applied
    return dict(case=row['case'],salt=salt,base=before['win'],alternative=after['win'],
                before=before['left'],after=after['left'],actions_old=before['items'],actions_new=after['items'],
                route_old=before['path'],route_new=after['path'])


def run(a):
    assert sys.platform=='win32' and __debug__ and sha(paired.EXE)==paired.MODEL
    assert a.name.isalnum() and 1<=a.salts<=256 and all(0<=k<1600 for k in a.ids)
    first,left=load(a.first)
    other,right=load(a.other)
    assert first.inventory==other.inventory and first.revival==other.revival
    assert first.mode=='move5' and first.priority==6 and first.shield==2 and first.mixed
    games=rows(WORK/'pilot')
    sites=[];tasks=[]
    for j in a.ids:
        old,old_game=trace(first,games[j],left[j])
        new,new_game=trace(other,games[j],right[j])
        d=difference(j,old,new)
        if d is None:
            print('skipped',j,flush=True)
            continue
        sites.append(d)
        print('site',j,d['previous']['step'],d['previous']['decision'],d['proposed']['decision'],flush=True)
        tasks.extend((games[j],first,d,k) for k in range(a.salts))
    assert sites
    destination=WORK/a.name;destination.mkdir()
    manifest=dict(args=vars(a),sites=sites,code=sha(HERE/'fork_review.py'),jobs=JOBS,threads=1,
                  plan48=plan48.LOCK,backend=paired.MODEL,files=match.fingerprints(other),
                  controls=match.fingerprints(first),starts=sha(WORK/'pilot'/'manifest.csv'),
                  head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    with ProcessPoolExecutor(JOBS) as pool,(destination/'changes.csv').open('x',newline='')as f:
        out=[]
        for k,r in enumerate(pool.map(one,tasks)):
            if not k:
                w=csv.DictWriter(f,list(r),lineterminator='\n');w.writeheader()
            w.writerow(r)
            out.append(r)
            if len(out)==a.salts:
                site=sites[k//a.salts]
                j=site['case']
                assert out[0]['route_old']==left[j]['path']
                attr=dict(base=sum(v['base'] for v in out),changed=sum(v['alternative']for v in out),
                          recovered=sum(v['base']<v['alternative'] for v in out),
                          lost=sum(v['base']>v['alternative'] for v in out),
                          ordinary_new=out[0]['after'],ordinary_base=out[0]['before'],
                          matches_continuation=out[0]['route_new']==right[j]['path'])
                site['result']=attr
                print(j,attr,flush=True);out=[]
    manifest['digest']=sha(destination/'changes.csv')
    (destination/'summary.json').write_text(json.dumps(manifest,sort_keys=True,indent=2)+'\n',newline='\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('ids',nargs='+',type=int)
    p.add_argument('--first',default='pref6')
    p.add_argument('--other',default='closeG4')
    p.add_argument('--salts',type=int,default=64)
    run(p.parse_args())
