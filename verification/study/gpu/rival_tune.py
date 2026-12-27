"""Train the two public policies directly on same-deal first/second comparisons.

All policy inputs are public feature rows. Only the loss sees alternative
outcomes. Full games use the usual C++ players, no runtime sample table.
"""
import argparse
import json
import math
from pathlib import Path
import numpy as np
import torch
from mirror import read,sha
from partnership import Partnership
from rival_fit import load,batches,paired_once
from export import export


def gap(net,x):
    # Both actors are per-option MLPs without context or links. Other
    # actions do not contribute to an option difference.
    mask=torch.ones(x.shape[:2],dtype=torch.bool,device=x.device)
    z=net(x,mask)[0]
    return z[:,1]-z[:,0]


def criterion(shift,margin,reward,temp,penalty,mode):
    """Two-arm expected return or a conditional (discordant) comparison."""
    relative=(shift-margin)/temp
    if mode=='choice':
        # The old probability term has zero gradient. Keep it for reporting.
        gain=reward*(relative.sigmoid()-(-margin/temp).sigmoid())
    else:
        signed=reward.sign()
        gain=reward.abs()*(torch.nn.functional.softplus(signed*margin/temp)-
                           torch.nn.functional.softplus(-signed*relative))
    drift=.5*penalty*shift.square()
    return 1000*(drift-gain).mean(),gain.detach()


def self_test():
    import itertools
    n=0
    for mode,margin,d in itertools.product(('choice','logit'),(0,.17,1.3),(-1.,-.22,0.,.4,1.)):
        x=torch.tensor([.06],dtype=torch.float64,requires_grad=True)
        def f(z):
            vals=torch.full_like(z,margin)
            return criterion(z,vals,torch.full_like(z,d),.24,.01,mode)[0]
        f(x).backward()
        deriv=(f(x+1e-6)-f(x-1e-6)).item()/2e-6
        assert abs(x.grad.item()-deriv)<1e-6
        z=torch.zeros_like(x,requires_grad=True)
        assert f(z).item()==0
        f(z).backward()
        assert d*z.grad.item()<0 if d else z.grad.item()==0.
        n+=1
    print(n,'paired objectives checked')


def player(info,device):
    a=info['args']
    net=Partnership(read(a['primary'],True),read(a['partner'],False),'both',0.)
    for m in (net.primary,net.partner):
        assert m.fuse is None and m.links is None
        m.critic.requires_grad_(False)
    return net.to(device).eval()


@torch.no_grad()
def cached(folder,blocks,teacher,device):
    # Check and memory-map inputs once, keep the large half-precision
    # matrices file-backed. Cache only the scalar reference predictions.
    saved=[]
    for x,y,margin in batches(folder,blocks):
        features=torch.from_numpy(x)
        base=gap(teacher,features.to(device).float())
        g=torch.tensor(margin,device=device)
        check=(g+base).abs()
        if not torch.isfinite(check).all():raise RuntimeError('non-finite input')
        saved.append((features,base,g,y))
    return saved


def delta(y,mix,device):
    size,before,after=torch.tensor(y[:,2:5].copy(),device=device).T
    return (1-mix)*((after==size).float()-(before==size).float())+mix*(after-before).float()/size


@torch.no_grad()
def report(policy,sets,device):
    count=swaps=plus=minus=improved=harmed=changed=0
    square=product=total=0.
    max_error=0.
    for x,old,margins,y in sets:
        shift=gap(policy,x.to(device).float())-old
        gain=delta(y,0.,device)
        flips=shift>margins
        swaps+=int(flips.sum())
        plus+=int((flips&(gain>0)).sum())
        minus+=int((flips&(gain<0)).sum())
        square+=shift.double().square().sum().item()
        product+=(gain*shift).double().sum().item()
        total+=gain.abs().sum().item()
        max_error=max(max_error,(margins+old).abs().max().item())
        n=int(y[:,0].max())+1
        earliest=np.full((n,1),-1,dtype=np.int16)
        score=np.zeros_like(earliest)
        paired_once(y[:,0],y[:,1],flips.cpu().numpy()[:,None],gain.cpu().numpy(),earliest,score)
        improved+=int((score>0).sum())
        harmed+=int((score<0).sum())
        changed+=int((earliest>=0).sum())
        count+=len(x)
    return dict(jobs=count,swaps=swaps,up=plus,down=minus,changed=changed,new_wins=improved,
                lost_wins=harmed,net=improved-harmed,rms=math.sqrt(square/count),
                mean_signed_change=product/max(1.,total),max_rounding=max_error)


def epoch(policy,sets,optim,args,rng,temperature,device):
    policy.train()
    count=steps=0
    seen=torch.zeros(3,device=device)
    # Each block holds complete deals; shuffle the block order and then
    # within each block. Keep its reference margin at the original FP32.
    for k in rng.permutation(len(sets)):
        host,old,margin,labels=sets[k]
        x=host.to(device)
        reward=delta(labels,args.mix,device)
        for j in torch.randperm(len(host),device=device).split(args.batch):
            # A very small fragment otherwise gets the same step size.
            shift=gap(policy,x[j].float())-old[j]
            loss,gain=criterion(shift,margin[j],reward[j],temperature,args.penalty,args.mode)
            optim.zero_grad(set_to_none=True)
            (loss*(len(j)/args.batch)).backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(),args.clip)
            optim.step()
            seen+=torch.stack([loss.detach()*len(j),gain.sum(),shift.detach().square().sum()])
            count+=len(j)
            steps+=1
    numbers=(seen/count).cpu().tolist()
    if not all(map(math.isfinite,numbers)):raise RuntimeError('nonfinite training')
    return dict(steps=steps,examples=count,train_loss=numbers[0],gain=numbers[1],rms=math.sqrt(numbers[2]))


def save(policy,step,out):
    policy.save(out,step)
    checks={}
    for name in ['player','partner']:
        q=out/f'{name}-{step}.pt'
        dst=q.with_suffix('.bin')
        export(q,dst)
        checks[name]=sha(dst)
    return checks


def main(args):
    if args.test:self_test();return
    if not args.out or args.out.exists():raise ValueError('Use a fresh output path')
    assert args.train and args.validation and args.train!=args.validation
    assert 0<args.epochs<=20 and 0<args.clip<=20 and 0<=args.mix<=1
    assert .02<=args.temp<=3 and .05<=args.decay<=1 and 0<args.penalty<=10
    assert 32<=args.batch<=65536
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    rng=np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    a,blocks,origin=load(args.train)
    ref,hold,trial=load(args.validation)
    for field in ['primary','partner','height','margin']:
        assert a['args'][field]==ref['args'][field]
    assert a['files'][a['args']['decks']]!=ref['files'][ref['args']['decks']]
    if args.limit:
        blocks=blocks[:args.limit]
        hold=hold[:min(2,args.limit)]
    net=player(a,args.device)
    optim=torch.optim.AdamW((v for v in net.parameters()if v.requires_grad),lr=args.lr,weight_decay=0.)
    args.out.mkdir(parents=True)
    h={k:sha(Path(__file__).with_name(k))for k in
       ('rival_tune.py','rival_fit.py','mirror.py','ppo.py','partnership.py','export.py')}
    info=dict(args=vars(args),code=h,training=origin,validation=trial,
              torch=torch.__version__,numpy=np.__version__)
    (args.out/'args.json').write_text(json.dumps(info,indent=2,default=str)+'\n')
    print('input',args.train,len(blocks),args.mode,args.penalty,flush=True)
    training=cached(args.train,blocks,net,args.device)
    checking=cached(args.validation,hold,net,args.device)
    control=report(net,checking,args.device)
    assert control['swaps']==0 and control['rms']==0.
    print('reference',control,flush=True)
    records=[dict(epoch=0,validation=control)]
    for i in range(1,args.epochs+1):
        temperature=args.temp*(args.decay**((i-1)/max(1,args.epochs-1)))
        stats=epoch(net,training,optim,args,rng,temperature,args.device)
        net.eval()
        files=save(net,i,args.out)
        stats2=report(net,checking,args.device)
        records.append(dict(epoch=i,temperature=temperature,fit=stats,validation=stats2,**files))
        print('epoch',i,stats2,flush=True)
        (args.out/'report.json').write_text(json.dumps(records,indent=2)+'\n')


if __name__=='__main__':
    if not __debug__:raise ValueError('Assertions required')
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path,nargs='?')
    p.add_argument('--train',type=Path,default=Path('out/study/rival3'))
    p.add_argument('--validation',type=Path,default=Path('out/study/rival-validation1'))
    p.add_argument('--test',action='store_true')
    p.add_argument('--mode',choices=['choice','logit'],default='choice')
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--epochs',type=int,default=6)
    p.add_argument('--lr',type=float,default=4e-5)
    p.add_argument('--mix',type=float,default=.35)
    p.add_argument('--clip',type=float,default=3.)
    p.add_argument('--temp',type=float,default=.32)
    p.add_argument('--decay',type=float,default=.55)
    p.add_argument('--penalty',type=float,default=.008)
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--batch',type=int,default=8192)
    p.add_argument('--seed',type=int,default=57362971)
    main(p.parse_args())
