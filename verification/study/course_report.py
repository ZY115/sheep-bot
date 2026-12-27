"""Compare alternative hidden priors over identical public observations.

Inputs for every arm are checked by the P1 auditor. Only searched edges
present in EVERY arm are used for the common-alternative rank diagnostic.
"""
from collections import Counter,defaultdict
import argparse
import json
from itertools import zip_longest
from pathlib import Path
from run import BASE,rows,indexed,sha
from diagnose import audit,frames,proof,facts,compare
from record import write,pack

TRIALS=['course1normal','course1guided','course1blend']
MATCH=['course1normal','coursematchguided','coursematchblend']
DRAWS=['count','eligible','unique','unsupported','failed','proved','modified','applied',
       'different','hidden','steps']


def score(cases,tag='all'):
    fields=sorted({k for r in cases for k in r})
    return [dict(group=tag,**{k:r.get(k,0) for k in fields}) for r in cases]


def route(r):
    values=Counter({k:int(r[k]) for k in DRAWS})
    assert all(v>=0 for v in values.values())
    assert values['unique']==values['unsupported']+values['proved']+values['failed']
    assert values['modified']<=values['proved']<=values['applied']<=values['eligible']<=values['count']
    assert values['different']<=values['hidden']<=values['steps']
    return values


def draw_totals(folder,subset=None):
    by_case=[]
    groups=defaultdict(Counter)
    for i,r in sorted(indexed(folder/'games.csv').items()):
        if subset is not None and i>=subset:continue
        samples=rows(folder/f'{i}.routes.csv')
        assert len(samples)==int(r['looks'])+int(r['review'])
        assert sum(x['round']=='1' for x in samples)==int(r['review'])
        stats=Counter()
        for x in samples:
            value=route(x)
            stats.update(value)
            groups['review' if x['round']=='1' else 'primary'].update(value)
            groups['total'].update(value)
        by_case.append(dict(arm=folder.name,case=i,**stats))
    return by_case,[dict(arm=folder.name,group=g,**v) for g,v in groups.items()]


def paired(judgements,groups,blocks):
    # Exclude zero visits and any root resolved by a proof. Operate on
    # first-round values alone, even when the final decision used a review.
    for g,stats in zip(groups,blocks):
        r=g[0]
        assert all(x['proven']==r['proven'] and x['engine']==r['engine'] for x in g)
        if r['engine']=='1':
            stats['primary_trees']+=1
            stats['proved_trees']+=int(r['proven'])
            if r['proven']=='0':
                stats['no_visits']+=sum(int(x['keep'])>0 and not int(x['runs']) for x in g)
                stats['searched']+=sum(int(x['runs'])>0 for x in g)
    if any(q[0]['proven']!='0' or q[0]['engine']!='1' for q in groups):return
    good=[];bad=[];common=[]
    for j,actions in enumerate(zip(*groups,strict=True)):
        r=actions[0]
        if not all(x['legal']=='1' and int(x['runs'])>0 for x in actions):continue
        common.append(j)
        code=int(judgements[r['x'],r['y']]['status'])
        if code==1:good.append(j)
        if code==0:bad.append(j)
    for g,stats in zip(groups,blocks):
        stats['common_count']+=len(common)
        stats['common_unknown']+=len(common)-len(good)-len(bad)
        if not good or not bad:continue
        stats['mixed']+=1
        stats['mixed_pairs']+=len(good)*len(bad)
        for field in ['win','value','runs','prior']:
            vals={j:float(g[j][field]) for j in good+bad}
            best=max(vals.values())
            same=[j for j,v in vals.items() if v==best]
            stats[field+'_top']+=sum(j in good for j in same)/len(same)
            stats[field+'_compare']+=sum(1 if vals[u]>vals[v] else .5 if vals[u]==vals[v] else 0
                                           for u in good for v in bad)


def report(dest,subset=None):
    manifest=indexed(BASE/'dev/manifest.csv')
    ref=BASE/'rootA'
    cases=indexed(ref/'games.csv')
    trials=indexed(BASE/'beamA/cases.csv')
    for i,r in indexed(BASE/'courtA/cases.csv').items():
        a=trials[i]
        assert int(r['lo'])<int(a['hi']) and int(a['lo'])<int(r['hi'])
        if (int(r['hi'])-int(r['lo']),int(r['unknown']))<(int(a['hi'])-int(a['lo']),int(a['unknown'])):
            trials[i]=dict(r,dir=BASE/'courtA')
    tables={k:indexed(BASE/k/'games.csv') for k in MATCH}
    sums={k:Counter() for k in MATCH}
    detail=[];per_case=[];cut=[]
    for i,r in sorted(cases.items()):
        if subset is not None and i>=subset:break
        label=trials[i]
        label.setdefault('dir',BASE/'beamA')
        taps,actual,judged=proof(i,label,ref,manifest[i],BASE/'dev')
        source=[];logs=[];stats=[Counter() for k in MATCH]
        for k in MATCH:
            f=BASE/k
            assert sha(f/f'{i}.taps.csv')==sha(ref/f'{i}.taps.csv')
            assert all(tables[k][i][x]==r[x] for x in ('n','win','steps','looks','path'))
            source.append(frames(f/f'{i}.roots.csv'))
            logs.append(iter(rows(f/f'{i}.routes.csv')))
        num=0
        for sets in zip_longest(*source):
            at=sets[0][0]
            matrix,anchor=[],int(at)+1==int(label['boundary'])
            record=dict(case=i,after=at,boundary=int(anchor))
            choices=[];num+=1
            for j,(clock,first,revisit) in enumerate(sets):
                assert clock==at
                base=sets[0]
                if j:
                    compare(first,base[1])
                    if revisit and base[2]:compare(revisit,base[2])
                for chunk in (first,revisit):
                    if not chunk:continue
                    draw=next(logs[j])
                    assert all(draw[k]==chunk[0][k] for k in ('after','round','view'))
                stats[j].update(audit(first,revisit,judged[at],0))
                delta,info=facts(first,revisit,judged[at],None if j else actual.get(at),anchor)
                stats[j].update(delta)
                matrix.append(first);choices.append(info)
                current=info['final'];original=choices[0]['final']
                if info['tile']!=choices[0]['tile']:
                    stats[j]['changed']+=1
                if not j:record.update(view=info['view'],legal=info['moves'],live=info['live'],unknown=info['unknown'])
                if delta['full']:
                    stats[j]['save']+=original==0 and current==1
                    stats[j]['cost']+=original==1 and current==0
                    if anchor:stats[j]['final_at_boundary']+=current==1
                if anchor:stats[j]['still_open']+=current==1
                for k in ('tile','final','pre','review','proof','engine'):
                    record[MATCH[j]+'_'+k]=info[k]
            paired(judged[at],matrix,stats)
            detail.append(record)
            if anchor:cut.append(record)
        assert num==int(r['looks'])
        assert all(next(w,None) is None for w in logs)
        for name,num in zip(MATCH,stats):
            sums[name].update(num);per_case.append(dict(case=i,arm=name,**num))
        if i%64==63:print(i+1,'tables checked',flush=True)
    draws=[];parts=[];versions={}
    for name in dict.fromkeys(TRIALS+MATCH):
        f=BASE/name
        versions[name]=json.loads((f/'meta.json').read_text())
        a,b=draw_totals(f,subset)
        parts+=a;draws+=b
    out=[dict(arm=name,**sums[name]) for name in MATCH]
    if subset is None:
        assert len(detail)==42027
        assert all(v['full']==26983 for v in sums.values())
    dest.mkdir(parents=True,exist_ok=False)
    write(dest/'routes-bycase.csv',parts)
    write(dest/'routes.csv',draws)
    write(dest/'matched.csv',score(out))
    write(dest/'matched-bycase.csv',score(per_case))
    if cut:write(dest/'lost.csv',cut)
    tmp=BASE/('diagnostic-'+dest.name+'.csv')
    write(tmp,detail)
    pack(tmp,dest/'actions.csv.gz')
    (dest/'attempts.json').write_text(json.dumps(dict(arms=versions,actions=sha(tmp)),indent=2)+'\n')
    for name,v in sums.items():
        print(name,*(v[k] for k in ('full','full_selected_dead','changed','save','cost','mixed',
              'value_top','value_compare','mixed_pairs')),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dest',type=Path)
    p.add_argument('--limit',type=int)
    p.add_argument('--repeat',action='store_true',help='internal consistency test using the normal traces')
    a=p.parse_args()
    if a.repeat:
        if not a.limit:raise ValueError('repeat is for smoke tests only')
        MATCH=['course1normal']
    report(a.dest,a.limit)
