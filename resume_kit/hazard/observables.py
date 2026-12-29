"""Root descriptors. This file receives only a snapshot and the public proposal."""
from collections import Counter,defaultdict
from math import isfinite
from typing import NamedTuple

GLOBAL=("slots bar_classes pairs free dim unread uncertain history kinds_in_view "
        "open_colors old_unsupported old_reliable immediate free_sets visible_sets "
        "unseen_required revealed_minimum new_types height_avg height_max tight_count "
        "advised_count best_win best_value").split()
COLOR=("old spare_triplets pair_needs_flip immediate builds_pair in_light dim_known taken_before "
       "frequency in10 in30 in60 gap seen_total sets_visible sets_bright min_unseen "
       "others height_gap duplicate_peak duplicate_unlock bright_completes in_bar_position "
       "known_completes").split()
LOCATION=("pile height unlock reveal unique share near same_xy past_overlap past_near "
          "bright_near fog_overlap fog_near own_covered all_covered dark_under known_under "
          "under_same blocked_alone shared_depth lone_known lone_unknown exposed_match "
          "exposed_clear").split()
AFTER=("slots pairs singletons locked loose guaranteed first_require shortfall "
       "immediate_available colors_releasable late_min max_supply new_min "
       "projected_sets projected_completes dim_to_match").split()
ROOT=("listed leading relative_rank runs win value delta_win delta_value").split()
ROUTE=("exact_index options no_debt low_peak peak5 peak4 peak3 max_recovered "
       "best_after best_after5 best_after4 free_drop released5 guaranteed_one "
       "first0 first1 first2 floor0 floor1 floor2 "
       "p00 p01 p02 p03 p10 p11 p12 p13 p20 p21 p22 p23").split()
FIELDS=[p+"_"+v for p,q in zip(("state","face","tile","after","solver","route"),
                      (GLOBAL,COLOR,LOCATION,AFTER,ROOT,ROUTE)) for v in q]
D=128
assert len(FIELDS)==len(set(FIELDS))==D


def eligible(s,a):
    if not a.options or a.options[0].route_moves>=0 or s.held>=0:return ()
    if not 3<=len(s.bar)<=5 or any(s.out) or s.mixed:return ()
    ids=tuple(i for i,t in enumerate(s.tiles) if t.lit)
    if len(ids)<2 or any(t.kind<0 or t.x>=1000 for t in s.tiles if t.lit):return ()
    return ids


def solution(plans,b,valid):
    highest=[-1]*3
    minimum=[7]*3
    threshold=[[7]*4 for _ in range(3)]
    cost=cost5=cost4=8
    saved=keep=-1
    for (e,r),p in plans.items():
        if r>highest[e] or r==highest[e] and p<minimum[e]:
            highest[e]=r
            minimum[e]=p
        for n in range(min(3,r)+1):
            threshold[e][n]=min(threshold[e][n],p)
        cost=min(cost,b+e-r)
        if p<=5:
            cost5=min(cost5,b+e-r)
            saved=max(saved,r)
        if p<=4:cost4=min(cost4,b+e-r)
        if not e:keep=max(keep,r)
    peak=min(plans.values(),default=7)
    return (valid,len(plans),highest[0]>=0,peak,peak<=5,peak<=4,peak<=3,max(highest),
            cost,cost5,cost4,keep,saved,cost<b,*highest,*minimum,
            *threshold[0],*threshold[1],*threshold[2])


def overlap(x,y,a,b):
    return abs(x-a)<8 and abs(y-b)<8


def pressure(n,hand,stock):
    # Exact old-supply bound, with a separate result when the previous tap
    # has itself cleared. Any further drawing after a full tray must clear.
    need=min((3-v for k,v in hand.items() if v+stock[k]>=3),default=4)
    if need==4 and any(c>=3 for c in stock.values()):need=3
    ret=sum(v for k,v in hand.items() if v+stock[k]>=3)
    single=sum(v==1 for v in hand.values())
    pairs=sum(v==2 for v in hand.values())
    possible=need<4 and need<=7-n
    immediate=sum(stock[k] for k,v in hand.items() if v==2)
    released=sum(1 for k,v in hand.items() if v and stock[k]+v>=3)
    residual=n-ret if n<=5 or immediate else n
    return need,single,pairs,possible,ret,immediate,released,residual


class Visible(NamedTuple):
    ids:tuple
    features:list


def matrix(s,a,network,bridges):
    ids=eligible(s,a)
    if not ids:return
    items=s.tiles
    ranks={v.tile:(pos,v) for pos,v in enumerate(a.options)}
    top=a.options[0]
    activation=network.features.matrix(s)
    values={}
    if activation:
        raw=network.net.apply(len(activation),network.features.storage)
        values={i:tuple(max(0.,w) for w in raw[8*j:8*j+6]) for j,i in enumerate(activation)}
    columns=bridges.read(s)
    valid=columns is not None
    if not columns:columns={}
    free=Counter(items[i].kind for i in ids)
    grip=Counter(s.bar)
    visible=Counter(t.kind for t in items if t.kind>=0)
    b=len(s.bar)
    all_known=visible+grip
    old=Counter(v[-1] for v in s.past)
    opens=free+grip
    gaps={k:(-total)%3 for k,total in all_known.items()}
    inventory=old+all_known
    repeats=defaultdict(list)
    seen=defaultdict(list)
    for step,z in enumerate(s.past):seen[z[-1]].append(len(s.past)-step)
    for i in ids:repeats[items[i].kind].append(i)
    geom={i:values.get(i,(0.,)*6) for i in ids}
    height=[v[0] for v in geom.values()]
    dark=[(i,t) for i,t in enumerate(items) if not t.lit]
    attached=defaultdict(list)
    for j,u in dark:
        covers=[i for i,t in enumerate(items) if i!=j and t.z>=u.z and overlap(u.x,u.y,t.x,t.y)]
        for i in covers:
            if items[i].lit:attached[i].append((u.kind,len(covers)))
    shared=(b,len(grip),b-len(grip),len(ids),len(dark),sum(t.kind<0 for _,t in dark),len(s.fog),
            len(s.past),len(all_known),len(free),sum(v for k,v in grip.items() if opens[k]<3),
            sum(v for k,v in grip.items() if opens[k]>=3),sum(free[k] for k,v in grip.items() if v==2),
            sum(v//3 for v in opens.values()),sum(v//3 for v in all_known.values()),sum(gaps.values()),
            len(s.past)+sum(all_known.values())+sum(gaps.values()),len(inventory)-len(old),
            sum(height)/len(height),max(height),sum(any(p<=5 for p in x.values()) for x in columns.values()),
            len(a.options),top.win,top.value)
    assert len(shared)==len(GLOBAL)
    table=[]
    for i in ids:
        t=items[i]
        x,y,k=t.x,t.y,t.kind
        others=[j for j in repeats[k] if j!=i]
        copy=max((geom[j][0] for j in others),default=0.)
        age=seen[k]
        immediate=grip[k]==2
        state=(grip[k],free[k]//3,grip[k]==1 and free[k]==1,immediate,grip[k]==1,free[k],visible[k]-free[k],
               old[k],old[k]/max(1,len(s.past)),sum(v<=10 for v in age),sum(v<=30 for v in age),
               sum(v<=60 for v in age),min(age,default=320),inventory[k],all_known[k]//3,opens[k]//3,
               gaps[k],len(others),geom[i][0]-copy,copy,max((geom[j][1] for j in others),default=0.),
               opens[k]>=3,s.bar.index(k) if k in grip else -1,all_known[k]>=3)
        pending=attached[i]
        born=[c for c,w in pending if w==1 and c>=0]
        post=grip.copy()
        if immediate:del post[k]
        else:post[k]+=1
        left=free.copy()
        left[k]-=1
        depth=Counter(v for v,w in pending if v>=0)
        density=tuple(max(abs(x-p[0]),abs(y-p[1])) for p in s.past)
        fog=tuple(max(abs(x-u),abs(y-v)) for u,v in s.fog)
        local=(t.pile,*geom[i],density.count(0),sum(v<8 for v in density),sum(v<16 for v in density),
              sum(max(abs(x-items[j].x),abs(y-items[j].y))<16 for j in ids)-1,
              sum(v<8 for v in fog),sum(v<16 for v in fog),sum(c==k for c in born),
              len(pending),sum(v<0 for v,w in pending),len(depth),depth[k],
              sum(w==1 for v,w in pending),sum(w for v,w in pending),len(born),
              sum(w==1 and v<0 for v,w in pending),sum(c in post for c in born),
              sum(post[c]==2 for c in born))
        n=sum(post.values())
        need,one,two,cert,ret,quick,used,floor=pressure(n,post,left)
        more=left+Counter(born)
        future=pressure(n,post,more)
        after=(n,two,one,n-ret,ret,cert or immediate,need,max(0,n+need-7),quick,used,floor,
               max((left[v] for v in post),default=0),future[7],sum(v//3 for v in (post+more).values()),
               future[3] or immediate,sum(post[c]>0 and left[c]+post[c]<3<=more[c]+post[c] for c in set(born)))
        pos,option=ranks.get(i,(len(ranks),None))
        prior=(bool(option),pos==0,pos/max(1,len(ranks)),option.runs if option else 0,
               option.win if option else 0.,option.value if option else 0.,
               option.win-top.win if option else 0.,option.value-top.value if option else 0.)
        row=shared+state+local+after+prior+solution(columns.get(i,{}),b,valid)
        assert len(row)==D and all(isfinite(x) for x in row)
        table.append(row)
    return Visible(ids,table)
