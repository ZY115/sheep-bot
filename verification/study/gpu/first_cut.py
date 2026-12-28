"""A single interpretable override on the first eligible public observation.

Sweep *all* cutoffs of one feature, retaining only record-breaking offers.
An earlier offer that leaves the ending unchanged can still censor a later
one. We therefore take the prefix maximum before filtering the outcomes.
The optimization is exact for single interventions on these frozen runs.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import numpy as np
import torch
from rival_fit import load,batches,sha

GAPS=(.35,1.5)
SIGNS=(1,-1)
D='cuda'


def raw(folder):
    cfg,blocks,report=load(folder)
    for b,(x,y,gap) in zip(blocks,batches(folder,blocks)):
        assert len(x)==b['jobs']
        # A batch may be stored in clock order rather than game order.
        order=np.lexsort((y[:,1],y[:,0]))
        label=y[order].copy()
        label[:,0]-=b['start']
        assert np.all(np.diff(512*label[:,0]+label[:,1])>0)
        assert np.all(gap<=cfg['args']['margin']+.00001)
        yield x[order],label,gap[order],b['games']


def reward(y):
    return (y[:,4]==y[:,2]).astype('i4')-(y[:,3]==y[:,2]).astype('i4')


@torch.no_grad()
def intervals(x,y,gap,n,device):
    ids=y[:,0].astype('i8')
    assert np.all((0<=ids)&(ids<n)) and np.all(np.diff(ids)>=0)
    length=np.bincount(ids,minlength=n)
    rank=np.arange(len(y))-(np.cumsum(length)-length)[ids]
    outcome=reward(y)
    k=outcome!=0
    pos=torch.tensor(ids,device=device)
    at=torch.tensor(rank,device=device)
    pick=torch.tensor(np.flatnonzero(k),device=device)
    margin=torch.tensor(gap,device=device)
    faces=torch.as_tensor(x,device=device).float()
    diff=faces[:,1]-faces[:,0]
    extent=int(length.max())
    earlier=torch.empty((n,extent+1,diff.shape[1]),device=device)
    for band in GAPS:
        for s in SIGNS:
            values=(diff*s).masked_fill((margin>band)[:,None],-torch.inf)
            earlier.fill_(-torch.inf)
            earlier[pos,at+1]=values
            best=earlier.cummax(1).values
            # Earlier offers occupy columns 1..at. The current row is
            # *excluded*; ties at the lower limit go to the earlier row.
            prior=best[pos[pick],at[pick]]
            yield (band,s),prior,values[pick],outcome[k]


def endpoints(before,now,r):
    # Every surviving event is active for STRICT lower < cutoff <= upper.
    keep=now>before
    if not keep.any():return (np.array([]),)*3
    edges=np.r_[now[keep],before[keep]]
    delta=r[keep]
    change=np.r_[delta,-delta].astype('i8')
    mass=np.r_[np.ones(len(delta),'i8'),-np.ones(len(delta),'i8')]
    order=np.argsort(-edges,kind='stable')
    edges=edges[order]
    last=np.r_[edges[:-1]!=edges[1:],True]
    quality=np.cumsum(change[order])[last]
    total=np.cumsum(mass[order])[last]
    assert (total>=np.abs(quality)).all() and not total[-1]
    return edges[last],(total+quality)//2,(total-quality)//2


def compute(folders,device):
    bank={(g,s):[] for g in GAPS for s in SIGNS}
    for path in folders:
        seen=0
        for x,y,gap,n in raw(path):
            for key,lo,hi,r in intervals(x,y,gap,n,device):
                bank[key].append((lo,hi,r))
            seen+=n
        print('profiles',path.name,seen,flush=True)
    rows=[]
    searched=0
    for (band,s),records in bank.items():
        lo,hi,r=zip(*records)
        a=torch.cat(lo).T.contiguous().cpu().numpy()
        b=torch.cat(hi).T.contiguous().cpu().numpy()
        label=np.concatenate(r)
        for j,(past,current) in enumerate(zip(a,b)):
            vals,up,down=endpoints(past,current,label)
            n=up+down
            valid=(vals>0)&np.isfinite(vals)&(n>=64)
            searched+=int(valid.sum())
            if not valid.any():continue
            for method in ('z','conservative'):
                score=(up-down)/np.sqrt(n+25) if method=='z'else up-down-2*np.sqrt(n)
                idx=int(np.argmax(np.where(valid,score,-np.inf)))
                rows.append(dict(method=method,band=band,sign=s,feature=j,threshold=float(vals[idx]),
                                 gain=int(up[idx]),loss=int(down[idx]),score=float(score[idx])))
    return rows,searched


def shortlist(rows,per_method):
    selected=[]
    used=set()
    for method in ('conservative','z'):
        count=0
        for row in sorted((r for r in rows if r['method']==method),key=lambda r:-r['score']):
            key=row['feature']
            if key in used:continue
            used.add(key)
            selected.append(row)
            count+=1
            if count==per_method:break
    return selected


def apply(x,y,gap,n,tests):
    # Independent direct scan by earliest index. All selected cutoffs
    # are tried against every row, including those with identical endings.
    a=np.array([z['feature'] for z in tests],dtype=np.int32)
    b=np.array([z['band'] for z in tests],dtype='f4')
    s=np.array([z['sign'] for z in tests],dtype='f4')
    c=np.array([z['threshold'] for z in tests],dtype='f4')
    diff=(x[:,1,a].astype('f4')-x[:,0,a].astype('f4'))*s
    hit=(diff>=c)&(gap[:,None]<=b)
    result=[]
    outcomes=reward(y)
    for j in range(len(tests)):
        indices=np.flatnonzero(hit[:,j])
        first=np.unique(y[indices,0],return_index=True)[1]
        sel=indices[first]
        assert len(sel)<=n
        v=outcomes[sel]
        result.append([len(sel),int((v>0).sum()),int((v<0).sum()),int(y[sel,1].sum())])
    return np.array(result,dtype='i8')


def direct(folders,tests):
    total=np.zeros((len(tests),4),dtype='i8')
    for p in folders:
        for args in raw(p):total+=apply(*args,tests)
    return total


def write(p,rows):
    with p.open('x',newline='')as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def evidence(n,rows,results):
    out=[]
    for j,(rule,(k,u,v,clock)) in enumerate(zip(rows,results),1):
        total=int(u+v)
        net=int(u-v)
        radius=196*math.sqrt((total-net*net/n)/(n*(n-1)))
        p=min(1.,2*sum(math.comb(total,i)for i in range(int(min(u,v))+1))/(1<<total))
        out.append(dict(rank=j,feature=rule['feature'],sign=rule['sign'],band=rule['band'],
                        threshold=rule['threshold'],games=n,triggered=int(k),step_sum=int(clock),
                        gain=int(u),loss=int(v),pp=100*net/n,low=100*net/n-radius,
                        high=100*net/n+radius,p=p))
    return out


def test(device):
    rng=np.random.default_rng(2828301)
    checked=0
    for _ in range(48):
        n=1+int(rng.integers(3,28))
        length=rng.integers(0,31,n)
        ids=np.repeat(np.arange(n),length)
        y=np.zeros((len(ids),6),dtype='i4')
        y[:,0]=ids
        y[:,1]=np.arange(len(ids))-(length.cumsum()-length)[ids]
        y[:,2]=42
        y[:,3]=rng.integers(40,43,n)[ids]
        y[:,4]=rng.integers(40,43,len(ids))
        gap=rng.choice([.05,.35,.36,1.5],size=len(ids)).astype('f4')
        x=rng.integers(-2,3,(len(ids),2,9)).astype('f2')
        for (band,s),lo,hi,r in intervals(x,y,gap,n,device):
            for f,(before,after) in enumerate(zip(lo.cpu().numpy().T,hi.cpu().numpy().T)):
                limits,up,down=endpoints(before,after,r)
                for th in (-5,-4,-3,-2,-1,0,1,2,3,4,5):
                    rule=dict(feature=f,sign=s,band=band,threshold=th)
                    _,u,v,_=apply(x,y,gap,n,[rule])[0]
                    ix=int((limits>=th).sum())-1
                    expect=(0,0)if ix<0 else(up[ix],down[ix])
                    assert (u,v)==expect
                    checked+=1
    print(checked,'first-trigger cutoff comparisons including tied ranks',flush=True)


def main(args):
    if args.test:return test(args.device)
    if not args.inputs or args.out is None or args.out.exists():raise ValueError('New destination required')
    records=[load(p)for p in args.inputs]
    n=sum(entry[2]['games']for entry in records)
    source={}
    for i,(cfg,_,report)in enumerate(records):
        a=cfg['args']
        assert a['margin']==1.5
        source[args.inputs[i].name]=dict(cfg=cfg,results=report)
        assert len(source)==i+1
        for other,_,_ in records[:i]:
            b=other['args']
            assert all(cfg['files'][a[k]]==other['files'][b[k]]for k in ('primary','partner','height'))
            if cfg['files'][a['decks']]==other['files'][b['decks']]:
                assert a['start']>=b['start']+b['count']or b['start']>=a['start']+a['count']
    info=dict(args=vars(args),inputs=source,games=n,code=sha(__file__),
              reader=sha(Path(__file__).with_name('rival_fit.py')),torch=torch.__version__)
    if args.rules:
        assert args.digest and sha(args.rules)==args.digest
        picked=json.loads(args.rules.read_text())['rules']
    else:
        if args.digest:raise ValueError('digest without rules')
        rows,probes=compute(args.inputs,args.device)
        picked=shortlist(rows,6)
        info.update(thresholds=probes,profiles=len(rows))
    print('replaying',len(picked),'rules',flush=True)
    results=direct(args.inputs,picked)
    if not args.rules:
        for d,(_,gain,loss,_) in zip(picked,results):
            assert (d['gain'],d['loss'])==(gain,loss)
    report=evidence(n,picked,results)
    args.out.mkdir()
    if not args.rules:write(args.out/'all.csv',rows)
    write(args.out/'pairs.csv',report)
    with (args.out/'plan.json').open('x',newline='\n')as f:
        json.dump(dict(**info,rules=picked),f,default=str,indent=2,allow_nan=False)
        f.write('\n')
    print('plan',sha(args.out/'plan.json'),flush=True)
    for row in report:
        print(row['rank'],row['feature'],row['sign'],round(row['threshold'],6),
              row['triggered'],row['gain'],row['loss'],round(row['pp'],4),flush=True)


if __name__=='__main__':
    if not __debug__:raise ValueError('Assertions required')
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path,nargs='?')
    parser.add_argument('--inputs',type=Path,nargs='+')
    parser.add_argument('--test',action='store_true')
    parser.add_argument('--rules',type=Path)
    parser.add_argument('--digest')
    parser.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    torch.set_num_threads(1)
    main(parser.parse_args())
