"""Compare two public actions conditional on either one deciding the game.

The sign of the expected binary return difference is the sign of the
conditional log odds whenever a switch has nonzero effect. We fit that
sign using only realised win flips (plus an optional progress ablation).
A tied result informs the scale, not which of the two choices is better.
All adjustments fold into the two existing public output layers.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from rival_fit import batches,load,encode,evaluate,save_pair,prove_equivalence
from mirror import sha,read
from partnership import Partnership


def calibrate(gap,sign,mass):
    # The incumbent leads by gap. Impose a non-negative prior advantage
    # without learning a position-dependent bias from the feature order.
    beta=0.
    for _ in range(16):
        p=torch.sigmoid(-beta*gap)
        grad=(gap*(p-sign)*mass).sum().item()
        curv=(gap.square()*p*(1-p)*mass).sum().item()
        new=max(0.,min(4.,beta+grad/max(curv,1.e-12)))
        if abs(new-beta)<1.e-12:break
        beta=new
    return beta


def solve(x,base,y,weight,precision):
    # Weighted logistic estimate with strictly positive regularization.
    # Use a double precision Newton solve. There is deliberately no
    # intercept so exchanging the two rows negates the log odds.
    weight=weight/weight.sum()
    z=torch.zeros_like(precision[:,0])
    def loss(w):
        d=base+x@w
        return ((torch.nn.functional.softplus(d)-d*y)*weight).sum()+.5*w@(precision@w)
    start=last=float(loss(z))
    for _ in range(12):
        p=torch.sigmoid(base+x@z)
        grad=x.T@(weight*(p-y))+precision@z
        if grad.abs().amax()<1.e-10:break
        h=x.T@((weight*p*(1-p))[:,None]*x)+precision
        newton=torch.linalg.solve(h,grad)
        for j in range(16):
            next_value=z-newton*(.5**j)
            value=float(loss(next_value))
            if value<=last+1.e-12:
                z=next_value;last=value;break
        else:raise RuntimeError('Failed line search')
    assert torch.isfinite(z).all() and last<=start+1.e-9
    return z,start,last


def test():
    torch.manual_seed(824718)
    dtype=torch.float64
    x=torch.randn((864,9),dtype=dtype)
    x[:,7]=x[:,5]
    m=(x[:,2]-.3*x[:,0]).abs()
    w=.2+torch.rand_like(m)
    y=(torch.rand_like(m)<torch.sigmoid(-m*.7+x[:,4])).double()
    beta=calibrate(m,y,w)
    assert 0<beta<2
    penalty=torch.eye(9,dtype=dtype)*.02
    a,old,new=solve(x,-beta*m,y,w,penalty)
    assert old>new
    # Relabel either orientation independently, including ties in inputs.
    for _ in range(40):
        s=torch.where(torch.rand_like(m)>.5,1.,-1.).double()
        b,_,other=solve(s[:,None]*x,-s*beta*m,torch.where(s>0,y,1-y),w,penalty)
        assert (a-b).abs().amax()<1.e-9 and abs(new-other)<1.e-9
    assert calibrate(m,torch.ones_like(m),w)==0
    assert calibrate(m,torch.zeros_like(m),w)==4
    print('40 pair relabelings invariant, endpoints checked',flush=True)


def gather(sources,net,a):
    dev=a.device
    cov=torch.zeros((a.width,a.width),device=dev,dtype=torch.float64)
    count=0
    rows=[]
    for folder,blocks in sources:
        for x,y,g in batches(folder,blocks):
            diff=encode(net,x,dev,a.width)
            count+=len(diff)
            cov+=diff.double().T@diff.double()
            _,_,n,old,alt,_=y.T
            keep=(old!=alt)
            select=torch.as_tensor(np.flatnonzero(keep),device=dev)
            label=(alt==n).astype(float)-(old==n).astype(float)
            amount=(alt-old)/n
            assert np.all(amount[label!=0]*label[label!=0]>0)
            target=torch.as_tensor(np.stack((g,label,amount),1)[keep],device=dev)
            rows.append((diff[select],target))
    return torch.cat([r[0]for r in rows]),torch.cat([r[1]for r in rows]),cov/count,count


def fit(x,target,cov,device):
    gap,win,amount=target.T
    width=x.shape[1]
    eye=torch.eye(width,device=device,dtype=torch.float64)
    scale=cov.trace()/width
    for partial in [0.,.15]:
        mass=win.abs()+amount.abs()*partial
        can=mass>0
        w=mass[can]
        difference=x[can].double()
        y=(amount[can]>0).double()
        m=gap[can]
        beta=calibrate(m,y,w)
        for penalty in [.003,.05,.75]:
            precision=penalty*(scale*eye+.3*cov)
            z,original,trained=solve(difference,-beta*m,y,w,precision)
            rms=float((z@(cov@z)).sqrt())
            assert rms>0
            for step in (.04,.12,.30,.60):
                yield (z*step/rms).cpu().numpy(),dict(partial=partial,total=len(w),beta=beta,penalty=penalty,
                    loss_before=original,loss_after=trained,rms=rms,step=step)


@torch.no_grad()
def main(a):
    if a.test:test();return
    if not a.out or a.out.exists():raise ValueError('Specify fresh output')
    if not a.train or not a.validation:raise ValueError('Specify train and validation')
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    configs=[]
    inputs=[]
    intervals={}
    val,check,stats=load(a.validation)
    options=val['args']
    for path in a.train:
        cfg,blocks,report=load(path)
        opts=cfg['args']
        for key in ['primary','partner','height','margin']:
            assert opts[key]==options[key] and (key=='margin'or cfg['files'][opts[key]]==val['files'][options[key]])
        deck=cfg['files'][opts['decks']]
        assert deck!=val['files'][options['decks']]
        start=opts['start']
        end=start+opts['count']
        for i,j in intervals.setdefault(deck,[]):assert i>=end or j<=start
        intervals[deck].append((start,end))
        inputs.append((path,blocks))
        configs.append(report)
    net=Partnership(read(options['primary'],True),read(options['partner'],False),'both',0.).eval().to(a.device)
    net.requires_grad_(False)
    x,y,cov,count=gather(inputs,net,a)
    flips=int((y[:,1]!=0).sum())
    assert count==sum(r['jobs'] for r in configs)
    assert flips==sum(r['gained']+r['lost'] for r in configs)
    print('pairs',count,'different lengths',len(x),'win flips',flips,flush=True)
    directions=list(fit(x,y,cov,a.device))
    coefficients=np.stack([x for x,_ in directions])
    error=prove_equivalence(net,*inputs[0],coefficients,a.device)
    info=dict(options=vars(a),training=configs,validation=stats,flips=flips,lengths=len(x),jobs=count,
              torch=torch.__version__,numpy=np.__version__,fold_error=error,
              code={name:sha(Path(__file__).with_name(name)) for name in (
                 'decisive.py','rival_fit.py','rival.py','mirror.py','ppo.py','partnership.py','export.py')})
    a.out.mkdir(parents=True,exist_ok=False)
    (a.out/'args.json').write_text(json.dumps(info,indent=2,default=str)+'\n')
    reports=[]
    for k,(direction,details)in enumerate(directions,1):
        pair=save_pair(net,a.out,k,direction)
        reports.append(dict(number=k,**details,**pair))
    for r,s in zip(reports,evaluate(a.validation,check,net,a,coefficients)):
        r.update(s)
        print('candidate',r['number'],s['up'],s['down'],s['new_wins'],s['lost_wins'],flush=True)
    (a.out/'report.json').write_text(json.dumps(reports,indent=2,default=float)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path,nargs='?')
    p.add_argument('--train',type=Path,nargs='+')
    p.add_argument('--validation',type=Path)
    p.add_argument('--test',action='store_true')
    p.add_argument('--width',type=int,choices=(128,208),default=208)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    if not __debug__:raise ValueError('Assertions required')
    main(p.parse_args())
