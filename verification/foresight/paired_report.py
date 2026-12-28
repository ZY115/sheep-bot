"""Paired, layout-stratified game summaries from plain or archived public tables."""
from collections import Counter,defaultdict
import math,argparse,json,csv,gzip
from foundation import WORK,HERE,sha,sha256


def read_run(key,root=WORK/'trials'):
    assert key.isalnum()
    directory=root/key
    meta=json.loads((directory/'meta.json').read_text(encoding='utf-8'))
    path=directory/'games.csv'
    if path.exists():
        body=path.read_bytes()
    else:
        body=gzip.decompress(path.with_suffix('.csv.gz').read_bytes())
        assert meta['games_sha256']==sha256(body).hexdigest()
    data=list(csv.DictReader(body.decode('utf-8-sig').splitlines()))
    assert data and all(int(row['case'])==i for i,row in enumerate(data))
    assert all(int(row['win'])==int(not int(row['left'])) and int(row['left'])%3==0 for row in data)
    assert meta['args']['name']==key and meta['jobs']==16 and meta['threads']==1
    return meta,data


def stats(v):
    n=len(v)
    top=sum(x>0 for x in v)
    down=sum(x<0 for x in v)
    delta=sum(v)/n
    sq=math.fsum((x-delta)**2 for x in v)
    return dict(n=n,saved=top,lost=down,delta=delta,variance=sq/(n-1) if n>1 else 0.)


def mcnemar(up,down):
    if not up+down:return 1.
    trials=up+down
    # Sum the exact binomial tail as integers. Divide only once.
    k=min(up,down);q=total=1
    for h in range(1,k+1):
        q=q*(trials-h+1)//h
        total+=q
    return min(1.,(total*2)/(1<<trials))


def compare(x,y):
    assert len(x)==len(y)
    diff=[];groups=defaultdict(list)
    for a,b in zip(x,y):
        assert all(a[k]==b[k]for k in ('case','group','n'))
        v=int(b['win'])-int(a['win'])
        diff.append(v);groups[a['group']].append(v)
    n=len(x)
    out=stats(diff)
    base=sum(int(u['win']) for u in x)
    revised=sum(int(u['win']) for u in y)
    assert revised-base==out['saved']-out['lost']
    changes={name:stats(e) for name,e in groups.items()}
    se=math.sqrt(math.fsum(v['variance']*v['n'] for v in changes.values()))/n
    d=out['delta']
    out.update(base=base,revised=revised,base_rate=base/n,rate=revised/n,
               low=d-1.959964*se,high=d+1.959964*se,
               p=mcnemar(out['saved'],out['lost']),
               fewer=math.fsum(int(a['left'])-int(b['left'])for a,b in zip(x,y))/n,
               groups=changes)
    return out


def overview(y):
    items=Counter(t for r in y for t in r['order'])
    use=Counter('.'.join(q.split('.')[1:3]) for r in y for q in r['items'].split())
    assert sum(use.values())==sum(items.values())
    basic=dict(actions=dict(items),timing=dict(use),steps=sum(int(v['steps'])for v in y),
               mean_left=math.fsum(int(v['left']) for v in y)/len(y))
    for k in ['entry_stop','no_return','six_total','trap_pick','proposed_six','chose_six','alternative_pair',
              'roots','joint','arms','probe','early','timing','face_roots','face_edits','later',
              'policy_calls','policy_both','policy_changes','policy_resources','policy_late']:
        if k in y[0]:basic['count_'+k]=sum(int(v[k]) for v in y)
    return basic


def paired(src,dst,root=WORK/'trials',across=False):
    am,x=read_run(src,root)
    bm,y=read_run(dst,root)
    for k in ('manifest','backend','policy','rollouts','threads','jobs','millis','compiler','flags','python'):
        assert am[k]==bm[k],(k,am[k],bm[k])
    for k,default in [('salt',0),('dataset',None),('mask','default')]:
        assert am['args'].get(k,default)==bm['args'].get(k,default)
    if not across:
        for k,default in [('revival',False),('inventory','MUS')]:
            assert am['args'].get(k,default)==bm['args'].get(k,default)
    return compare(x,y),overview(y)


def show(src,names,root,groups=False,actions=False,across=False):
    for n in names:
        r,usage=paired(src,n,root,across)
        print(f"{src} vs {n}  {r['base']} -> {r['revised']} / {r['n']}"
              f"  +{r['saved']} -{r['lost']}  {100*r['delta']:+.3f} pp"
              f"  [{100*r['low']:+.3f},{100*r['high']:+.3f}] p={r['p']:.5g}"
              f"  fewer={r['fewer']:.3f} irreversible={usage.get('count_no_return','?')}")
        if groups:
            print(' '.join(f"{g} {t['saved']-t['lost']:+d}"for g,t in r['groups'].items()))
        if actions:print(json.dumps(usage,sort_keys=True))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source')
    p.add_argument('names',nargs='+')
    p.add_argument('--archive',action='store_true')
    p.add_argument('--groups',action='store_true')
    p.add_argument('--actions',action='store_true')
    p.add_argument('--across',action='store_true')
    a=p.parse_args()
    root=HERE/'results' if a.archive else WORK/'trials'
    show(a.source,a.names,root,a.groups,a.actions,a.across)
