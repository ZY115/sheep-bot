"""Conditional inferences from same-attempt overlap and inventory before/after the shuffle.

Unseen arrangements are hypotheses. Only counts and summary diagnostics may leave this file.
"""
from collections import Counter
from itertools import combinations
from math import comb
import sys
from evidence import HERE,WORK,save,digest,read_recent,before_change,partial,read_state
from screens import overlap,board,collect,solve_geometry,locate,check_masks,observations
from transfer import cells


def rows(events):
    earlier=list(before_change(events))
    later=[e for e in events if e['event']=='plan' and e['situation']['mixed']]
    a,b=[e['situation'] for e in [earlier[-1],later[0]]]
    assert a['past']==b['past'] and len(a['past'])==187
    assert all(a[k]==b[k] for k in ['bar','out','cleared','kinds'])
    assert len({r[-1] for r in a['past']})==a['kinds']==15
    maps=[]
    for plans in (earlier,later):
        graph={}
        for e in plans:
            old,lit=read_state(e['situation'])
            for p,c in (old|lit).items():assert graph.setdefault(p,c)==c
        maps.append(collect(plans,graph))
    past,_=board(a)
    assert len(past)==187
    for p,k in past.items():assert all(g['names'][p]==k for g in maps)
    return maps,past


def facts():
    groups,past=rows(read_recent()[2])
    core,_,_,before=solve_geometry(groups[:1])
    allmap,_,_,after=solve_geometry(groups)
    assert all(not d[k] for d in [before,after] for k in
               ['depth_disagree','relative_disagree','conflicts','ties','free','unresolved','wrong_depth'])
    assert all(allmap[p]==d for p,d in core.items())
    assert len(core)==210 and len(allmap)==214
    central={p:d for p,d in core.items() if p not in groups[0]['pile']}
    bands={j:{p[:2] for p,d in central.items() if d==j} for j in set(central.values())}
    assert all(len(bands[j])==6 and bands[j]==bands[6+(j%2)] for j in range(6,15))
    assert all(bands[j]<=bands[6+j%2] for j in range(15,max(bands)+1))
    new=set(allmap)-set(core)
    assert len(new)==4 and all(p[:2] in bands[6+allmap[p]%2] for p in new)
    return groups,past,core,allmap,bands


def lattice(order,bands,n,index):
    # Keep the upper observed area and alternate the six-position motif.
    fixed={p:d for p,d in order.items() if d<15}
    assert len(fixed)==200
    count=Counter(p[:2] for p in fixed)
    full,tail=divmod(n-len(fixed),6)
    for j in range(15,16+full):
        points=sorted(bands[6+j%2])
        if j==15+full:points=list(combinations(points,tail))[index]
        for x,y in points:
            d=1+max((z for (u,v,c),z in fixed.items() if abs(u-x)<8 and abs(v-y)<8),default=0)
            assert d==j
            count[x,y]+=1
            fixed[x,y,count[x,y]]=d
    assert len(fixed)==n and all(fixed.get(p)==d for p,d in order.items())
    return fixed


def quotas(groups,n):
    assert n%3==0
    q,r=divmod(n//3,15)
    lo=Counter()
    for g in groups:lo|=Counter(g['names'].values())
    forced=[k for k in range(15) if lo[k]>3*q]
    if max(lo.values())>3*(q+1) or len(forced)>r:return
    for high in combinations(sorted(set(range(15))-set(forced)),r-len(forced)):
        active=set(forced)|set(high)
        yield tuple(3*(q+int(k in active)) for k in range(15))


def check_geometry(groups,order,old):
    fits=[]
    for g in groups:
        extra=missing=other=0
        uncovered=0
        prior={p:{q for q in order if order[q]<d and overlap(q,p)} for p,d in order.items()}
        for past,lit,seen in g['history']:
            assert all(prior[p]<=past for p in past)
            available={p for p in order if p not in past and prior[p]<=past}
            missing+=len(lit-available)
            extra+=len(available-lit)
            other+=len(available-lit-g['pile'])
            assert seen<=order.keys()
            for p in order.keys()-old.keys():
                # If a known card at the same address still covers p there is no exposure.
                if p[2]>1 and (p[0],p[1],p[2]-1) not in past:continue
                mask=0
                for q in prior[p]-past:mask|=cells(*p[:2],*q[:2])
                uncovered=max(uncovered,64-mask.bit_count())
        fits.append(dict(frames=len(g['history']),missed=missing,delayed_stack=extra-other,
                         other_extra=other,max_area_new=uncovered))
    return fits


def main():
    assert __debug__ and sys.platform=='win32'
    groups,past,initial,d,bands=facts()
    meta=dict(source={x:digest(HERE/x) for x in ['screens.py','towers.py','evidence.py','prequential.py','transfer.py']},
              initial=len(initial),after=len(d),extra_match=len(d.keys()-initial.keys()),
              same_history=len(past),aligned_kinds=len(set(past.values())),families={})
    meta['known']=[len(g['names']) for g in groups]
    meta['above_15']=[sum(n>15 for n in Counter(g['names'].values()).values()) for g in groups]
    meta['bands']={j:len(s) for j,s in sorted(bands.items())}
    meta['union']=dict(sorted(Counter(d.values()).items()))
    # The first newly appended location is on layer 16. A covering relation
    # can only hide more area when extending the periodic part further.
    ref=lattice(d,bands,240,0)
    meta['fits']=check_geometry(groups,ref,d)
    for n in range(219,271,3):
        q=sum(1 for _ in quotas(groups,n))
        if not q:continue
        count=comb(6,(n-200)%6)
        for j in range(count):
            test=lattice(d,bands,n,j)
            assert all(test.get(p)==z for p,z in ref.items() if z<=20)
            assert all((p[0],p[1],p[2]-1) in ref and
                       (p[0],p[1],p[2]-1) not in set.union(*(g['taken'] for g in groups))
                       for p,z in test.items() if z>20 and z<=22)
        meta['families'][n]=dict(geometries=count,quota_vectors=q,height=max(test.values()))
    prior=observations()
    meta['across']={}
    for (i,a),(j,b) in combinations(prior.items(),2):
        left,right=a['levels'],b['levels']
        same=set(left)&set(right)
        meta['across'][f'{i}-{j}']=dict(coordinate_occurrences=len(same),
                                      differing_depth=sum(left[p]!=right[p] for p in same))
    stats=solve_geometry([prior[i] for i in [2,3,4]])[-1]
    meta['combined_diagnostics']=stats
    print('recognition',meta['known'],meta['above_15'],meta['fits'])
    print('candidates',meta['families'])
    print('cross',meta['across'])
    save('towers',meta)


if __name__=='__main__':
    main()
