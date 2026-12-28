"""Check probability calibration and sign of one-action improvements.
Select training length on a development fold. The independent games have
one row per supported, top-three, win-changing alternative. No new policy
win rate can be inferred without testing on complete games.
"""
import argparse
from pathlib import Path
import csv
import json
import numpy as np
from contrast import signature,B,D


def rows(f):
    with f.open() as g:return list(csv.DictReader(g))


def write(p,tab):
    with p.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=tab[0].keys())
        w.writeheader();w.writerows(tab)


def select(folder):
    lines=rows(folder/'diagnostics.csv')
    winner=min((r for r in lines if r['partition']=='1'),key=lambda r:float(r['nll']))
    return int(winner['round']),float(winner['nll'])


def predict(folder,x,cuts,k):
    text=(folder/'trees.txt').read_text().splitlines()
    h,b=text[0].split()
    h=int(h)
    val=np.full(x.shape[1],float(b),dtype=np.float32)
    assert len(text)>k
    for line in text[1:k+1]:
        a=line.split()
        assert len(a)==3*h+(1<<h)
        leaf=np.zeros(len(val),dtype=np.int32)
        for j in range(h):
            feature,bound,level=a[3*j:3*j+3]
            d,t=int(feature),int(bound)
            assert 0<=t<cuts[d,0] and np.float32(level)==cuts[d,t+1]
            leaf+=(x[d]>t).astype(np.int32)<<j
        val+=np.array(a[3*h:],dtype=np.float32)[leaf]
    return val


def stats(name,score,y,fold):
    b=y[:,-1]==fold
    target=y[b,4]
    votes=score[b].astype('f8')
    prob=1/(1+np.exp(-votes))
    loss=np.logaddexp(0,votes*(1-2*target))
    label=target==1
    n=len(prob)
    return dict(model=name,subset=fold,n=n,wins=int(label.sum()),baseline=int((~label).sum()),
                logloss=float(loss.mean()),brier=float(((prob-target)**2).mean()),
                correct=int(((votes>0)==label).sum()),predicted_up=int((votes>0).sum()))


def tables(dest,scores,y):
    summary=[];thresholds=[];reliability=[]
    for name,z in scores.items():
        for fold in (1,2):
            summary.append(stats(name,z,y,fold))
            check=y[:,-1]==fold
            p=1/(1+np.exp(-z[check].astype('f8')))
            group=y[check,0];target=y[check,4];ranks=y[check,2]
            for k in (1,2,3,0):
                valid=(ranks==k) if k else np.ones_like(p,dtype=bool)
                buckets=np.digitize(p,[.10,.20,.30,.35,.40,.45,.475,.50,.525,.55,.575,.60,.65,.70])
                for b in sorted(set(buckets[valid])):
                    mask=valid&(buckets==b)
                    reliability.append(dict(model=name,subset=fold,rank=k,bucket=int(b),rows=int(mask.sum()),
                        boards=int(np.unique(group[mask]).size),mean=float(p[mask].mean()),actual=float(target[mask].mean())))
                for level in (.4,.45,.475,.49,.50,.51,.525,.55,.575,.60,.65):
                    mask=valid&(p>level)
                    count=int(mask.sum())
                    up=int(target[mask].sum());down=count-up
                    totals=np.bincount(group[mask],2*target[mask]-1,minlength=65536 if fold==1 else 4096)
                    # Keep all signs from a board in one cluster and include
                    # zero-change boards, never treat alternatives as games.
                    blocks=8192 if fold==1 else 4096
                    if fold==1:totals=totals[7::8]
                    assert len(totals)==blocks and totals.sum()==up-down
                    radius=float(1.96*np.sqrt(blocks)*totals.std(ddof=1))
                    thresholds.append(dict(model=name,subset=fold,rank=k,cut=level,n=count,up=up,down=down,
                       net=up-down,boards=len(np.unique(group[mask])),low=up-down-radius,high=up-down+radius))
    write(dest/'scores.csv',summary)
    write(dest/'thresholds.csv',thresholds)
    write(dest/'calibration.csv',reliability)
    print([r for r in summary if r['model']=='selected' or (r['subset']==2 and r['model']=='mean')],flush=True)


def audit(src,dest,models):
    dest.mkdir(exist_ok=False)
    meta=json.loads((src/'manifest.json').read_text())
    for k,v in meta['output'].items():assert signature(src/(k+'.bin'))==v
    y=np.fromfile(src/'y.bin',dtype='<i4').reshape(-1,6)
    x=np.memmap(src/'x.bin',mode='r',dtype=np.uint8).reshape(3*D,len(y))
    cuts=np.fromfile(src/'cuts.bin',dtype='<f4').reshape(-1,B)
    choices={d.name:select(d) for d in models}
    winner=min(choices,key=lambda n:choices[n][1])
    print('selected on training development fold',winner,choices[winner],flush=True)
    specs={}
    scores={}
    for path in models:
        name=path.name
        step,loss=choices[name]
        f=predict(path,x,cuts,step)
        r=stats(name,f,y,1)
        assert abs(r['logloss']-loss)<2e-6
        scores[name]=f
        specs[name]=dict(parameters=(path/'params.txt').read_text().strip(),round=step,diagnostics=signature(path/'diagnostics.csv'),
                         trees=signature(path/'trees.txt'),nll=loss)
    scores['mean']=np.stack(list(scores.values())).mean(0)
    scores['selected']=scores[winner]
    tables(dest,scores,y)
    report=dict(data=meta,selected=winner,models=specs)
    (dest/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    lines=(next(f for f in models if f.name==winner)/'trees.txt').read_text().splitlines()
    (dest/'best.txt').write_text('\n'.join(lines[:1+choices[winner][0]])+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('src',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('models',nargs='+',type=Path)
    a=p.parse_args()
    audit(a.src,a.out,a.models)
